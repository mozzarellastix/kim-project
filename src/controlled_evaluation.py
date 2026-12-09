"""Matched-input calibration and scoring. Only validation is accepted here."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

from .experiments import file_digest, split_digest
from .unet.predict import load_model
from .unet.evaluate_watershed import (load_target_instances, tune_parameters,
                                     _resize_labels, WatershedParameters)
from .unet.watershed import watershed_instances, connected_component_instances
from .yoloseg.metrics import aggregate_rows, evaluate_single_image, compute_iou_matrix, match_instances

CONFIDENCES = (.05, .10, .15, .20, .25, .30, .40, .50, .65)
NMS_THRESHOLDS = (.30, .40, .50, .60, .70)
TIMING = 'batch1_common_rgb_square_no_visualization_v2'


def load_input(root, image_id, device):
    with Image.open(root / image_id / 'images' / f'{image_id}.png') as source:
        rgb = source.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
    values = np.asarray(rgb, dtype=np.float32) / 255.
    return torch.from_numpy(values).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)


def restore_masks(masks, shape):
    if not len(masks):
        return np.zeros((0, *shape), dtype=np.uint8), np.zeros(0, dtype=bool)
    if masks.shape[1:] != shape:
        masks = np.stack([cv2.resize(m.astype('uint8'), (shape[1], shape[0]),
                                    interpolation=cv2.INTER_NEAREST) for m in masks])
    keep = np.any(masks, axis=(1, 2))
    return masks[keep].astype('uint8'), keep


def labels_to_masks(labels, shape):
    labels = _resize_labels(labels, shape)
    ids = np.unique(labels)
    ids = ids[ids > 0]
    return np.stack([labels == i for i in ids]).astype('uint8') if len(ids) else np.zeros((0, *shape), dtype='uint8')


def yolo_predict(model, tensor, shape, confidence, nms):
    result = model.predict(tensor, imgsz=256, conf=confidence, iou=nms,
                           max_det=1000, retina_masks=True, device=str(tensor.device.index),
                           half=False, verbose=False)[0]
    if result.masks is None:
        return np.zeros((0, *shape), dtype='uint8'), np.zeros(0, dtype='float32')
    masks, keep = restore_masks(result.masks.data.cpu().numpy() > .5, shape)
    return masks, result.boxes.conf.cpu().numpy()[keep]


def calibrate_yolo(model, root, ids, targets, device):
    results = []
    for nms in NMS_THRESHOLDS:
        counts = {conf: [0, 0, 0] for conf in CONFIDENCES}
        for image_id, gt in zip(ids, targets):
            tensor = load_input(root, image_id, device)
            masks, scores = yolo_predict(model, tensor, gt.shape[1:], CONFIDENCES[0], nms)
            iou, _ = compute_iou_matrix(masks, gt)
            for confidence in CONFIDENCES:
                match = match_instances(iou[scores >= confidence], .5)
                for i, key in enumerate(('tp', 'fp', 'fn')):
                    counts[confidence][i] += match[key]
        for confidence in CONFIDENCES:
            tp, fp, fn = counts[confidence]
            results.append({'confidence': confidence, 'nms_iou': nms, 'tp': tp, 'fp': fp, 'fn': fn,
                            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0})
    # First candidate wins ties; order is fixed in source before training.
    best = max(results, key=lambda r: r['f1'])
    return {'confidence': best['confidence'], 'nms_iou': best['nms_iou'], 'max_det': 1000}, results


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows):
    result = aggregate_rows(rows)
    differences = np.array([r['predicted_instances'] - r['target_instances'] for r in rows])
    result['count_mae'] = float(np.mean(abs(differences)))
    result['count_bias'] = float(np.mean(differences))
    counts = np.array([r['target_instances'] for r in rows])
    median = float(np.median(counts))
    result['nuclei_count_median'] = median
    result['nuclei_count_groups'] = {}
    for name, keep in [('low', counts <= median), ('high', counts > median)]:
        selected = [r for r, take in zip(rows, keep) if take]
        result['nuclei_count_groups'][name] = aggregate_rows(selected)
    return result


@torch.no_grad()
def evaluate(model_name, folder, root, split, device):
    ids = split['val']
    destination = folder / 'val'
    destination.mkdir(exist_ok=True)
    final = folder / ('final.pt' if model_name == 'unet' else 'train_run/weights/final.pt')
    metadata = json.loads((folder / 'run_metadata.json').read_text())
    assert metadata['training_complete'] and metadata['checkpoint_selection'] == 'fixed_final_epoch'
    assert metadata['checkpoint_sha256'] == file_digest(final)
    targets = []
    for image_id in ids:
        masks = load_target_instances(root / image_id)
        assert masks
        targets.append(np.stack(masks).astype('uint8'))
    if model_name == 'unet':
        model, _ = load_model(final, device)
        probabilities = []
        for image_id in ids:
            probabilities.append(torch.sigmoid(model(load_input(root, image_id, device)))[0, 0].cpu().numpy())
        probabilities = np.stack(probabilities)
        parameters, calibration = tune_parameters(probabilities, [list(t) for t in targets], scale=2, backend='skimage')
        parameters = parameters.__dict__
        (folder / 'watershed_parameters.json').write_text(json.dumps(parameters, indent=2))
        np.savez_compressed(destination / 'validation_probabilities.npz', probabilities=probabilities)
    else:
        model = YOLO(str(final))
        parameters, calibration = calibrate_yolo(model, root, ids, targets, device)
    assert len(calibration) == 45
    write_csv(destination / 'calibration_candidates.csv', calibration)
    selection = {'selected_on': 'val', 'objective': 'pooled_instance_f1_iou_0.50',
                 'candidate_count': 45, 'parameters': parameters,
                 'checkpoint_sha256': file_digest(final), 'checkpoint_selection': 'fixed_final_epoch'}
    (folder / 'postprocessing_selection.json').write_text(json.dumps(selection, indent=2))
    # Warm up using validation only, never a held-out final-test image.
    tensor = load_input(root, ids[0], device)
    if model_name == 'unet': model(tensor)
    else: yolo_predict(model, tensor, targets[0].shape[1:], parameters['confidence'], parameters['nms_iou'])
    rows = []
    cc_rows = []
    for image_id, gt in zip(ids, targets):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        tensor = load_input(root, image_id, device)
        torch.cuda.synchronize(device)
        preprocessed = time.perf_counter()
        if model_name == 'unet':
            probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
            torch.cuda.synchronize(device)
            inferred = time.perf_counter()
            labels, _, _ = watershed_instances(probability, **parameters)
            predicted = labels_to_masks(labels, gt.shape[1:])
            confidence = np.ones(len(predicted), dtype='float32')
        else:
            predicted, confidence = yolo_predict(model, tensor, gt.shape[1:], parameters['confidence'], parameters['nms_iou'])
            inferred = None
        foreground = np.any(predicted, axis=0) if len(predicted) else np.zeros(gt.shape[1:], dtype=bool)
        torch.cuda.synchronize(device)
        finished = time.perf_counter()
        # Metric computation and compressed prediction writes are outside timing.
        result = evaluate_single_image(predicted, foreground, gt, np.any(gt, axis=0))
        result.update(image_id=image_id, preprocess_ms=(preprocessed-started)*1000,
                      inference_ms=((inferred or finished)-preprocessed)*1000,
                      postprocess_ms=(finished-inferred)*1000 if inferred else 0.0,
                      time_ms=(finished-started)*1000,
                      image_pixels=int(np.prod(gt.shape[1:])),
                      nuclei_per_million_pixels=len(gt)/np.prod(gt.shape[1:])*1e6)
        rows.append(result)
        pred_folder = destination / 'predictions'
        pred_folder.mkdir(exist_ok=True)
        save = {'packed_masks': np.packbits(predicted, axis=2), 'mask_shape': predicted.shape,
                'confidence': confidence}
        if model_name == 'unet':
            cc_start = time.perf_counter()
            cc = labels_to_masks(connected_component_instances(probability, threshold=parameters['threshold'],
                                                               min_size=parameters['min_size']), gt.shape[1:])
            cc_fg = np.any(cc, axis=0) if len(cc) else np.zeros(gt.shape[1:], dtype=bool)
            cc_post = (time.perf_counter()-cc_start)*1000
            cc_result = evaluate_single_image(cc, cc_fg, gt, np.any(gt, axis=0))
            cc_result.update(image_id=image_id, preprocess_ms=result['preprocess_ms'],
                             inference_ms=result['inference_ms'], postprocess_ms=cc_post,
                             time_ms=result['preprocess_ms']+result['inference_ms']+cc_post,
                             image_pixels=result['image_pixels'], nuclei_per_million_pixels=result['nuclei_per_million_pixels'])
            cc_rows.append(cc_result)
            assert np.array_equal(cc_fg, foreground)
            save.update(packed_cc_masks=np.packbits(cc, axis=2), cc_mask_shape=cc.shape)
        np.savez_compressed(pred_folder / f'{image_id}.npz', **save)
    summary = summarize_rows(rows)
    summary.update(evaluation_split='val', training_seed=metadata['training_seed'],
                   split_sha256=split_digest(split), checkpoint_sha256=file_digest(final),
                   checkpoint_selection='fixed_final_epoch', input_image_size=256,
                   input_resize_policy='PIL_bilinear_square', parameters=parameters,
                   timing_protocol=TIMING, timing_gpu=torch.cuda.get_device_name(device),
                   parameter_count=metadata['parameter_count'], calibration_candidates=45,
                   calibration_objective='pooled_instance_f1_iou_0.50')
    if cc_rows:
        summary['connected_component_baseline'] = summarize_rows(cc_rows)
        write_csv(destination / 'connected_components_per_image.csv', cc_rows)
    prefix = 'watershed' if model_name == 'unet' else 'yoloseg'
    write_csv(destination / f'{prefix}_per_image.csv', rows)
    (destination / f'{prefix}_metrics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['unet', 'yolo'], required=True)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data/stage1_train'))
    parser.add_argument('--split-file', type=Path, default=Path('experiments/shared_split.json'))
    args = parser.parse_args()
    split = json.loads(args.split_file.read_text())
    # This command deliberately exposes no test-split selector.
    evaluate(args.model, args.folder, args.data_dir, split, torch.device('cuda:0'))


if __name__ == '__main__':
    main()
