#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Train a video classification model."""
import copy
import numpy as np
import pprint
import torch
import torch.nn.functional as F
import cv2
from fvcore.nn.precise_bn import get_bn_modules, update_bn_stats

import slowfast.models.losses as losses
import slowfast.models.optimizer as optim
import slowfast.utils.checkpoint as cu
import slowfast.utils.distributed as du
import slowfast.utils.logging as logging
import slowfast.utils.metrics as metrics
import slowfast.utils.misc as misc
import slowfast.visualization.tensorboard_vis as tb
from slowfast.datasets import loader
from slowfast.datasets.mixup import MixUp
from slowfast.models import build_model
from slowfast.utils.meters import AVAMeter, EpochTimer, FixationMeter, GazeEvalMeter, TrainGazeMeter, TrainMeter, ValMeter
from slowfast.utils.multigrid import MultigridSchedule
from slowfast.utils.utils import frame_softmax

logger = logging.get_logger(__name__)


def amp_dtype(cfg):
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[cfg.TRAIN.MIXED_PRECISION_DTYPE]


def train_epoch(
    train_loader,
    model,
    optimizer,
    scaler,
    train_meter,
    cur_epoch,
    cfg,
    writer=None,
):
    """
    Perform the video training for one epoch.
    Args:
        train_loader (loader): video training loader.
        model (model): the video model to train.
        optimizer (optim): the optimizer to perform optimization on the model's parameters.
        train_meter (TrainMeter): training meters to log the training performance.
        cur_epoch (int): current epoch of training.
        cfg (CfgNode): configs. Details can be found in slowfast/config/defaults.py
        writer (TensorboardWriter, optional): TensorboardWriter object to writer Tensorboard log.
    """
    # Enable train mode.
    model.train()
    train_meter.iter_tic()
    data_size = len(train_loader)

    if cfg.MIXUP.ENABLE:
        mixup_fn = MixUp(
            mixup_alpha=cfg.MIXUP.ALPHA,
            cutmix_alpha=cfg.MIXUP.CUTMIX_ALPHA,
            mix_prob=cfg.MIXUP.PROB,
            switch_prob=cfg.MIXUP.SWITCH_PROB,
            label_smoothing=cfg.MIXUP.LABEL_SMOOTH_VALUE,
            num_classes=cfg.MODEL.NUM_CLASSES,
        )

    nonfinite_steps = 0
    fix_meter = FixationMeter("train", "train") if cfg.FIX_HEAD.ENABLE else None
    for cur_iter, (inputs, labels, labels_hm, _, meta) in enumerate(train_loader):
        # Transfer the data to the current GPU device.
        if cfg.NUM_GPUS:
            if isinstance(inputs, (list,)):
                for i in range(len(inputs)):
                    inputs[i] = inputs[i].cuda(non_blocking=True)
            else:
                inputs = inputs.cuda(non_blocking=True)
            labels = labels.cuda()
            labels_hm = labels_hm.cuda()

        # Update the learning rate.
        lr = optim.get_epoch_lr(cur_epoch + float(cur_iter) / data_size, cfg)
        optim.set_lr(optimizer, lr)

        train_meter.data_toc()
        if cfg.MIXUP.ENABLE:  # default false
            samples, labels = mixup_fn(inputs[0], labels)
            inputs[0] = samples

        with torch.autocast("cuda", dtype=amp_dtype(cfg), enabled=cfg.TRAIN.MIXED_PRECISION):
            if cfg.DETECTION.ENABLE:
                preds = model(inputs, meta["boxes"])
            else:
                preds = model(inputs)
            if cfg.FIX_HEAD.ENABLE:
                preds, fix_logits = preds

            # Explicitly declare reduction to mean.
            loss_fun = losses.get_loss_func(cfg.MODEL.LOSS_FUNC)
            if cfg.MODEL.LOSS_FUNC == 'bce_logit':
                weight = torch.tensor([20.]).cuda()
                loss_fun = loss_fun(reduction='mean', pos_weight=weight)
            elif cfg.MODEL.LOSS_FUNC == 'kldiv':
                loss_fun = loss_fun()
            else:
                loss_fun = loss_fun(reduction='mean')

            # KL-Divergence
            preds = frame_softmax(preds, temperature=2)
            if cfg.TRAIN.DATASET == "gazelle" and cfg.GAZELLE.MASK_LOSS:
                loss = loss_fun(preds, labels_hm, mask=labels[:, :, 2] == 0)  # fixation frames only
            else:
                loss = loss_fun(preds, labels_hm)
            if cfg.FIX_HEAD.ENABLE:  # fixation/saccade head: weighted BCE next to the KL loss
                fix_labels = labels[:, :, 3]  # this GPU's, before labels are gathered across GPUs below
                fix_loss = losses.fixation_bce(fix_logits, fix_labels, cfg.FIX_HEAD.CLASS_WEIGHTS)
                loss = cfg.FIX_HEAD.GAZE_LOSS_WEIGHT * loss + cfg.FIX_HEAD.LOSS_WEIGHT * fix_loss

        # Skip a step whose loss is not finite on any rank (all ranks must agree,
        # or DDP's gradient all-reduce desynchronizes); abort if it persists.
        finite = torch.isfinite(loss.detach()).float()
        if cfg.NUM_GPUS > 1:
            finite = du.all_reduce([finite], average=False)[0] / cfg.NUM_GPUS
        if finite.item() < 1:
            nonfinite_steps += 1
            logger.warning(f"Non-finite loss at epoch {cur_epoch + 1} iter {cur_iter + 1}; skipping step "
                           f"({nonfinite_steps} in a row)")
            if nonfinite_steps >= cfg.TRAIN.MAX_NONFINITE_STEPS:
                misc.check_nan_losses(loss.detach() * float("nan"))
            optimizer.zero_grad()
            train_meter.iter_tic()
            continue
        nonfinite_steps = 0

        # Perform the backward pass.
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        # Unscales the gradients of optimizer's assigned params in-place
        scaler.unscale_(optimizer)
        # Clip gradients if necessary
        if cfg.SOLVER.CLIP_GRAD_VAL:
            torch.nn.utils.clip_grad_value_(model.parameters(), cfg.SOLVER.CLIP_GRAD_VAL)
        elif cfg.SOLVER.CLIP_GRAD_L2NORM:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.SOLVER.CLIP_GRAD_L2NORM)
        # Update the parameters.
        scaler.step(optimizer)
        scaler.update()

        if cfg.MIXUP.ENABLE:
            _top_max_k_vals, top_max_k_inds = torch.topk(labels, 2, dim=1, largest=True, sorted=True)
            idx_top1 = torch.arange(labels.shape[0]), top_max_k_inds[:, 0]
            idx_top2 = torch.arange(labels.shape[0]), top_max_k_inds[:, 1]
            preds = preds.detach()
            preds[idx_top1] += preds[idx_top2]
            preds[idx_top2] = 0.0
            labels = top_max_k_inds[:, 0]

        if cfg.DETECTION.ENABLE:
            if cfg.NUM_GPUS > 1:
                loss = du.all_reduce([loss])[0]
            loss = loss.item()

            # Update and log stats.
            train_meter.update_stats(None, None, None, loss, lr)
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars({"Train/loss": loss, "Train/lr": lr}, global_step=data_size * cur_epoch + cur_iter)

        else:
            # Gather all the predictions across all the devices to perform ensemble.
            if cfg.NUM_GPUS > 1:
                loss = du.all_reduce([loss])[0]  # average across all processes
                preds, labels_hm, labels = du.all_gather([preds, labels_hm, labels])  # gather (concatenate) across all processes

            loss = loss.item()
            if fix_meter is not None:
                fix_meter.update(fix_logits.detach(), fix_labels, fix_loss.item())

            # PyTorch
            preds_rescale = preds.detach().view(preds.size()[:-2] + (preds.size(-1) * preds.size(-2),))
            preds_rescale = (preds_rescale - preds_rescale.min(dim=-1, keepdim=True)[0]) / (preds_rescale.max(dim=-1, keepdim=True)[0] - preds_rescale.min(dim=-1, keepdim=True)[0] + 1e-6)
            preds_rescale = preds_rescale.view(preds.size())
            f1, recall, precision, threshold = metrics.adaptive_f1(preds_rescale, labels_hm, labels, dataset=cfg.TRAIN.DATASET)
            auc = metrics.auc(preds_rescale, labels_hm, labels, dataset=cfg.TRAIN.DATASET)

            # Update and log stats.
            train_meter.update_stats(f1, recall, precision, auc, threshold, loss, lr,
                                     mb_size=inputs[0].size(0) * max(cfg.NUM_GPUS, 1))  # If running  on CPU (cfg.NUM_GPUS == 0), use 1 to represent 1 CPU.

            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {
                        "Train/loss": loss,
                        "Train/lr": lr,
                        "Train/F1": f1,
                        "Train/Recall": recall,
                        "Train/Precision": precision,
                        "Train/AUC": auc
                    },
                    global_step=data_size * cur_epoch + cur_iter,
                )

        train_meter.iter_toc()  # measure all reduce for this meter
        train_meter.log_iter_stats(cur_epoch, cur_iter)
        train_meter.iter_tic()

    # Log epoch stats.
    train_meter.log_epoch_stats(cur_epoch)
    train_meter.reset()
    if fix_meter is not None:
        fix_meter.log_epoch_stats(cur_epoch, cfg)


@torch.no_grad()
def eval_epoch(val_loader, model, val_meter, cur_epoch, cfg, writer=None):
    """
    Evaluate the model on the val set.
    Args:
        val_loader (loader): data loader to provide validation data.
        model (model): model to evaluate the performance.
        val_meter (GazeEvalMeter): meter instance to record and calculate the metrics.
        cur_epoch (int): number of the current epoch of training.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter, optional): TensorboardWriter object
            to writer Tensorboard log.
    """

    # Evaluation mode enabled. The running stats would not be updated.
    model.eval()
    val_meter.iter_tic()
    fix_meter = FixationMeter(val_meter.split_name, "val") if cfg.FIX_HEAD.ENABLE else None

    for cur_iter, (inputs, labels, labels_hm, _, meta) in enumerate(val_loader):
        if cfg.NUM_GPUS:
            # Transfer the data to the current GPU device.
            if isinstance(inputs, (list,)):
                for i in range(len(inputs)):
                    inputs[i] = inputs[i].cuda(non_blocking=True)
            else:
                inputs = inputs.cuda(non_blocking=True)
            labels = labels.cuda()
            labels_hm = labels_hm.cuda()

        val_meter.data_toc()

        if cfg.DETECTION.ENABLE:
            # Compute the predictions.
            preds = model(inputs, meta["boxes"])
            ori_boxes = meta["ori_boxes"]
            metadata = meta["metadata"]

            if cfg.NUM_GPUS:
                preds = preds.cpu()
                ori_boxes = ori_boxes.cpu()
                metadata = metadata.cpu()

            if cfg.NUM_GPUS > 1:
                preds = torch.cat(du.all_gather_unaligned(preds), dim=0)
                ori_boxes = torch.cat(du.all_gather_unaligned(ori_boxes), dim=0)
                metadata = torch.cat(du.all_gather_unaligned(metadata), dim=0)

            val_meter.iter_toc()
            # Update and log stats.
            val_meter.update_stats(preds, ori_boxes, metadata)

        else:
            with torch.autocast("cuda", dtype=amp_dtype(cfg), enabled=cfg.TRAIN.MIXED_PRECISION and cfg.NUM_GPUS > 0):
                preds = model(inputs)
            if cfg.FIX_HEAD.ENABLE:
                preds, fix_logits = preds
                fix_logits = fix_logits.float()
            preds = frame_softmax(preds.float(), temperature=2)  # KLDiv

            if cfg.DATA.MULTI_LABEL:
                if cfg.NUM_GPUS > 1:
                    preds, labels = du.all_gather([preds, labels])
            else:
                # Gather all the predictions across all the devices to perform ensemble.
                if cfg.NUM_GPUS > 1:
                    if fix_meter is not None:
                        fix_logits = du.all_gather([fix_logits])[0]
                    preds, labels_hm, labels = du.all_gather([preds, labels_hm, labels])
                if fix_meter is not None:
                    fix_meter.update(fix_logits, labels[:, :, 3],
                                     losses.fixation_bce(fix_logits, labels[:, :, 3], cfg.FIX_HEAD.CLASS_WEIGHTS).item())

                # PyTorch
                preds_rescale = preds.detach().view(preds.size()[:-2] + (preds.size(-1) * preds.size(-2),))
                preds_rescale = (preds_rescale - preds_rescale.min(dim=-1, keepdim=True)[0]) / (preds_rescale.max(dim=-1, keepdim=True)[0] - preds_rescale.min(dim=-1, keepdim=True)[0] + 1e-6)
                preds_rescale = preds_rescale.view(preds.size())

                val_meter.iter_toc()
                # Update and log stats.
                val_meter.update_stats(preds_rescale, labels_hm, labels, dataset=cfg.TRAIN.DATASET)

        val_meter.log_iter_stats(cur_epoch, cur_iter)
        val_meter.iter_tic()

    # Log epoch stats.
    stats = val_meter.log_epoch_stats(cur_epoch)
    if fix_meter is not None:
        fix_stats = fix_meter.log_epoch_stats(cur_epoch, cfg)
        if writer is not None:
            prefix = "Val" if val_meter.split_name == "val" else f"Val/{val_meter.split_name}"
            writer.add_scalars({f"{prefix}/FixBalancedAcc": fix_stats["balanced_accuracy"],
                                f"{prefix}/FixF1": fix_stats["fix_f1"], f"{prefix}/SaccF1": fix_stats["sacc_f1"]},
                               global_step=cur_epoch)
    if writer is not None and not cfg.DETECTION.ENABLE:
        prefix = "Val" if val_meter.split_name == "val" else f"Val/{val_meter.split_name}"
        writer.add_scalars({
            f"{prefix}/F1": stats["f1"],
            f"{prefix}/Recall": stats["recall"],
            f"{prefix}/Precision": stats["precision"],
            f"{prefix}/AUC": stats["auc"],
        }, global_step=cur_epoch)
    val_meter.reset()


def build_val(cfg):
    """
    Build one (loader, meter) per validation split. Gazelle evaluates every
    split in cfg.GAZELLE.VAL_SPLITS; other datasets use their single val split.
    Returns:
        dict: split name -> (val_loader, val_meter).
    """
    if cfg.TRAIN.DATASET == "gazelle":
        val_loaders = {name: loader.construct_loader(cfg, "val", split_name=name) for name in cfg.GAZELLE.VAL_SPLITS}
    else:
        val_loaders = {"val": loader.construct_loader(cfg, "val")}

    vals = {}
    for name, val_loader in val_loaders.items():
        if len(val_loader) == 0:
            logger.warning(f"Validation split {name} has no clips; skipping it.")
            continue
        if cfg.DETECTION.ENABLE:
            vals[name] = (val_loader, AVAMeter(len(val_loader), cfg, mode="val"))
        else:
            vals[name] = (val_loader, GazeEvalMeter(len(val_loader), cfg, name))
    return vals


def calculate_and_update_precise_bn(loader, model, num_iters=200, use_gpu=True):
    """
    Update the stats in bn layers by calculate the precise stats.
    Args:
        loader (loader): data loader to provide training data.
        model (model): model to update the bn stats.
        num_iters (int): number of iterations to compute and update the bn stats.
        use_gpu (bool): whether to use GPU or not.
    """

    def _gen_loader():
        for inputs, *_ in loader:
            if use_gpu:
                if isinstance(inputs, (list,)):
                    for i in range(len(inputs)):
                        inputs[i] = inputs[i].cuda(non_blocking=True)
                else:
                    inputs = inputs.cuda(non_blocking=True)
            yield inputs

    # Update the bn stats.
    update_bn_stats(model, _gen_loader(), num_iters)


def build_trainer(cfg):
    """
    Build training model and its associated tools, including optimizer,
    dataloaders and meters.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    Returns:
        model (nn.Module): training model.
        optimizer (Optimizer): optimizer.
        train_loader (DataLoader): training data loader.
        precise_bn_loader (DataLoader): training data loader for computing
            precise BN.
        train_meter (TrainMeter): tool for measuring training stats.
        vals (dict): split name -> (val_loader, val_meter), see build_val.
    """
    # Build the video model and print model statistics.
    model = build_model(cfg)
    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    # Construct the optimizer.
    optimizer = optim.construct_optimizer(model, cfg)

    # Create the video train and val loaders.
    train_loader = loader.construct_loader(cfg, "train")
    precise_bn_loader = loader.construct_loader(cfg, "train", is_precise_bn=True)
    # Create meters.
    train_meter = TrainGazeMeter(len(train_loader), cfg)
    vals = build_val(cfg)

    return (
        model,
        optimizer,
        train_loader,
        precise_bn_loader,
        train_meter,
        vals,
    )


def train(cfg):
    """
    Train a video model for many epochs on train set and evaluate it on val set.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    """
    # Set up environment.
    du.init_distributed_training(cfg)
    # Set random seed from configs.
    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)

    # Setup logging format.
    logging.setup_logging(cfg.OUTPUT_DIR)

    # Init multigrid.
    multigrid = None
    if cfg.MULTIGRID.LONG_CYCLE or cfg.MULTIGRID.SHORT_CYCLE:
        multigrid = MultigridSchedule()
        cfg = multigrid.init_multigrid(cfg)
        if cfg.MULTIGRID.LONG_CYCLE:
            cfg, _ = multigrid.update_long_cycle(cfg, cur_epoch=0)
    # Print config.
    logger.info("Train with config:")
    logger.info(pprint.pformat(cfg))

    # Build the video model and print model statistics.
    model = build_model(cfg)
    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    # Construct the optimizer.
    optimizer = optim.construct_optimizer(model, cfg)
    # Create a GradScaler for mixed precision training (bf16 has fp32's range and needs none)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.TRAIN.MIXED_PRECISION and amp_dtype(cfg) == torch.float16)

    # Load a checkpoint to resume training if applicable.
    start_epoch = cu.load_train_checkpoint(cfg, model, optimizer, scaler if cfg.TRAIN.MIXED_PRECISION else None)

    # Create the video train and val loaders.
    train_loader = loader.construct_loader(cfg, "train")
    precise_bn_loader = (loader.construct_loader(cfg, "train", is_precise_bn=True) if cfg.BN.USE_PRECISE_STATS else None)

    # Create meters.
    if cfg.DETECTION.ENABLE:
        train_meter = AVAMeter(len(train_loader), cfg, mode="train")
    else:
        train_meter = TrainGazeMeter(len(train_loader), cfg)
    vals = build_val(cfg)

    # set up writer for logging to Tensorboard format.
    if cfg.TENSORBOARD.ENABLE and du.is_master_proc(cfg.NUM_GPUS * cfg.NUM_SHARDS):
        writer = tb.TensorboardWriter(cfg)
    else:
        writer = None

    # Perform the training loop.
    logger.info("Start epoch: {}".format(start_epoch + 1))

    epoch_timer = EpochTimer()
    for cur_epoch in range(start_epoch, cfg.SOLVER.MAX_EPOCH):
        if cfg.MULTIGRID.LONG_CYCLE:
            cfg, changed = multigrid.update_long_cycle(cfg, cur_epoch)
            if changed:
                (
                    model,
                    optimizer,
                    train_loader,
                    precise_bn_loader,
                    train_meter,
                    vals,
                ) = build_trainer(cfg)

                # Load checkpoint.
                if cu.has_checkpoint(cfg.OUTPUT_DIR):
                    last_checkpoint = cu.get_last_checkpoint(cfg.OUTPUT_DIR)
                    assert "{:05d}.pyth".format(cur_epoch) in last_checkpoint
                else:
                    last_checkpoint = cfg.TRAIN.CHECKPOINT_FILE_PATH
                logger.info("Load from {}".format(last_checkpoint))
                cu.load_checkpoint(last_checkpoint, model, cfg.NUM_GPUS > 1, optimizer)

        # Shuffle the dataset.
        loader.shuffle_dataset(train_loader, cur_epoch)  # Seems not work when GPU=1

        # Train for one epoch.
        epoch_timer.epoch_tic()
        train_epoch(
            train_loader=train_loader,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            train_meter=train_meter,
            cur_epoch=cur_epoch,
            cfg=cfg,
            writer=writer,
        )
        epoch_timer.epoch_toc()
        logger.info(
            f"Epoch {cur_epoch} takes {epoch_timer.last_epoch_time():.2f}s. Epochs "
            f"from {start_epoch} to {cur_epoch} take "
            f"{epoch_timer.avg_epoch_time():.2f}s in average and "
            f"{epoch_timer.median_epoch_time():.2f}s in median."
        )
        logger.info(
            f"For epoch {cur_epoch}, each iteraction takes "
            f"{epoch_timer.last_epoch_time()/len(train_loader):.2f}s in average. "
            f"From epoch {start_epoch} to {cur_epoch}, each iteraction takes "
            f"{epoch_timer.avg_epoch_time()/len(train_loader):.2f}s in average."
        )

        is_checkp_epoch = cu.is_checkpoint_epoch(cfg, cur_epoch, None if multigrid is None else multigrid.schedule)
        is_eval_epoch = misc.is_eval_epoch(cfg, cur_epoch, None if multigrid is None else multigrid.schedule)

        # Compute precise BN stats.
        if ((is_checkp_epoch or is_eval_epoch) and cfg.BN.USE_PRECISE_STATS and len(get_bn_modules(model)) > 0):
            calculate_and_update_precise_bn(
                loader=precise_bn_loader,
                model=model,
                num_iters=min(cfg.BN.NUM_BATCHES_PRECISE, len(precise_bn_loader)),
                use_gpu=cfg.NUM_GPUS > 0,
            )
        _ = misc.aggregate_sub_bn_stats(model)  # seems no influence

        # Save a checkpoint.
        if is_checkp_epoch:
            cu.save_checkpoint(
                path_to_job=cfg.OUTPUT_DIR,
                model=model,
                optimizer=optimizer,
                epoch=cur_epoch,
                cfg=cfg,
                scaler=scaler if cfg.TRAIN.MIXED_PRECISION else None,
            )
        # Evaluate the model on validation set.
        if is_eval_epoch:
            for val_loader, val_meter in vals.values():
                eval_epoch(val_loader, model, val_meter, cur_epoch, cfg, writer)

    if writer is not None:
        writer.close()

    logger.info("Training finished!")
