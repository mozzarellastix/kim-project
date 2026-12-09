"""Command-line entry point to prepare DSB2018 YOLO dataset and fine-tune YOLOv8n-Seg."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.segment.train import SegmentationTrainer

from .data import build_yolo_dataset, create_shared_splits, find_image_dirs
from ..experiments import file_digest, run_metadata, validate_split


class SquareSegmentationTrainer(SegmentationTrainer):
    """Keep the opted-in control's validation inputs square at the stated size."""

    def build_dataset(self, img_path, mode="train", batch=None):
        from ultralytics.data import build_yolo_dataset as build_ultralytics_dataset
        from ultralytics.utils.torch_utils import unwrap_model

        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_ultralytics_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=stride
        )


class ControlledSquareSegmentationTrainer(SquareSegmentationTrainer):
    """Random initialization with the original COCO-width classifier topology."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        from ultralytics.nn.tasks import SegmentationModel
        model = SegmentationModel(cfg, nc=80, ch=self.data['channels'], verbose=verbose)
        head = model.model[-1]
        assert not head.end2end and self.data['nc'] == 1
        for branch in head.cv3:
            original = branch[-1]
            branch[-1] = torch.nn.Conv2d(original.in_channels, 1, 1)
        head.nc = 1
        head.no = 1 + head.reg_max * 4
        model.yaml['nc'] = 1
        head.bias_init()
        # No checkpoint or pretrained tensor is loaded by this method.
        assert sum(p.numel() for p in model.parameters()) == 3_390_771
        return self.set_model_names_for_load(model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n-Seg for nucleus instance segmentation")
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--yolo-dir", type=Path, default=Path("datasets/dsb2018_yolo"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/yolov8n_seg"))
    parser.add_argument("--unet-split", type=Path, default=None, help="Optional path to Silvia's split.json")
    parser.add_argument("--split-file", type=Path, default=None, help="Fixed train/val/test JSON, preserved exactly")
    parser.add_argument("--split-seed", type=int, default=42, help="Data split seed; independent of training --seed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--split-mode",
        choices=("shared_unet", "legacy_numpy"),
        default="shared_unet",
        help="Use 'shared_unet' to share the exact 536 training images with Silvia's U-Net.",
    )
    parser.add_argument("--weights", type=str, default="yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--square-resize", action="store_true",
                        help="Opt-in matched-resolution control: PIL RGB square resize, including validation")
    parser.add_argument("--controlled-training", action="store_true",
                        help="Shared scratch training policy with final-epoch FP32 checkpoint")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    id_to_path = find_image_dirs(args.data_dir)
    if args.split_file is not None and args.unet_split is not None:
        raise ValueError("Use only one of --split-file and --unet-split")
    splits = create_shared_splits(
        list(id_to_path.keys()),
        seed=args.split_seed,
        mode=args.split_mode,
        unet_split_path=args.split_file or args.unet_split,
    )
    validate_split(splits, id_to_path, require_test=True)
    split_file = args.output_dir / "split.json"
    split_file.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    yaml_path = args.output_dir / "dsb2018.yaml"
    stats = build_yolo_dataset(id_to_path, splits, args.yolo_dir, yaml_path, clean=True,
                               square_size=args.imgsz if args.square_resize else None)
    print(
        f"Prepared YOLO dataset ({splits.get('mode', 'explicit')}) -> "
        f"Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])} "
        f"(Total nuclei: {stats['total_nuclei']:,})"
    )

    model = YOLO(args.weights)
    if args.controlled_training and not args.weights.endswith(('.yaml', '.yml')):
        raise ValueError('Controlled initialization requires a model YAML, not pretrained weights')
    param_count = sum(p.numel() for p in model.model.parameters())
    print(f"Model: {args.weights} | Parameters: {param_count:,} | Device: {args.device}")

    t0 = time.perf_counter()
    metadata = run_metadata(args, splits, args.device)
    metadata["initial_weights_sha256"] = file_digest(Path(args.weights)) if Path(args.weights).is_file() else None
    metadata["initial_model_config"] = model.model.yaml
    metadata["dataset_conversion"] = stats
    metadata_path = args.output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    options = {}
    if args.controlled_training:
        from ..controlled_training import yolo_options
        options = yolo_options(args.batch)
        def configure_control(trainer):
            # Decay zero keeps EMA identical to current parameters, with no averaging.
            trainer.ema.decay = lambda updates: 0.0
            assert trainer.accumulate == 1
            assert isinstance(trainer.optimizer, torch.optim.AdamW)
        def save_final(trainer):
            if trainer.epoch + 1 == trainer.epochs:
                from ultralytics.utils.torch_utils import unwrap_model
                final = deepcopy(unwrap_model(trainer.model)).float().cpu()
                final.criterion = None
                torch.save({'model': final, 'ema': None, 'epoch': trainer.epoch,
                            'train_args': vars(trainer.args), 'version': __import__('ultralytics').__version__,
                            'selection_rule': 'fixed_final_epoch'},
                           args.output_dir / 'train_run/weights/final.pt')
        model.add_callback('on_pretrain_routine_end', configure_control)
        model.add_callback('on_fit_epoch_end', save_final)
    model.train(
        trainer=(ControlledSquareSegmentationTrainer if args.controlled_training else
                 SquareSegmentationTrainer if args.square_resize else None),
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        cache=True,
        overlap_mask=True,
        seed=args.seed,
        device=args.device,
        project=str(args.output_dir.resolve()),
        name="train_run",
        exist_ok=True,
        workers=args.workers,
        **options,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0
    metadata.update(training_seconds=elapsed_min * 60, training_complete=True,
                    initial_pretrained_parameter_count=param_count,
                    parameter_count=sum(p.numel() for p in model.model.parameters()))
    metadata["resolved_training_args"] = dict(model.trainer.args.__dict__)
    metadata["actual_optimizer"] = type(model.trainer.optimizer).__name__
    if args.controlled_training:
        metadata.update(checkpoint_selection='fixed_final_epoch', gradient_accumulation=1,
                        precision='float32', ema=False, pretrained=False,
                        checkpoint_sha256=file_digest(args.output_dir / 'train_run/weights/final.pt'))
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"Finished YOLOv8n-Seg training in {elapsed_min:.2f} minutes.")


if __name__ == "__main__":
    main()
