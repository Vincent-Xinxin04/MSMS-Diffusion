# -*- coding: utf-8 -*-
"""
Created on Sat Aug 12 20:47:14 2023

@author: apurv
"""
import yaml
from utils import DatasetBuilder, MultiView_data, collate_contr_views, Print, load_models, contrastive_loss
from utils import fp_bce_loss, fp_cos_loss, fp_cos, print_hp, Spectra_data, collate_spectra_data, augmented_cand_loss
from utils import MyEarlyStopping, save_all_models, set_saved_best_model_names, augmented_cand_loss_spec
from dataset import load_contrastive_data, load_spectra_data
import sys
import os
import random
import numpy as np
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm
import torch
import pickle
from models import MolEnc, SpecEncMLP_BIN
import matplotlib.pyplot as plt
import time
import dgl

def train_contr(dataset_builder, molgraph_dict, params, output, device, data_path, no_data):
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world_size = torch.distributed.get_world_size() if distributed else 1
    is_primary = rank == 0

    if not no_data:
        if is_primary:
            Print("Loading Contrastive Data...", output)
        contr_dict, contr_key_list = load_contrastive_data(dataset_builder, params, device)
        if is_primary:
            Print("Done Loading Contrastive Data with {} objects".format(len(contr_dict)), output)
        contr_ds = MultiView_data(molgraph_dict, contr_dict, contr_key_list, 2)
        collate_fn = collate_contr_views(
            molgraph_dict, params, dataset_builder.cand_dict_train,
            dataset_builder.cand_molgraph_dict, dataset_builder.mol_dict, device,
        )
        sampler = DistributedSampler(
            contr_ds, num_replicas=world_size, rank=rank, shuffle=True,
            seed=int(params.get('seed', 42)),
        ) if distributed else None
        train_dl = DataLoader(
            contr_ds, batch_size=params['batch_size_train_contr'],
            shuffle=sampler is None, sampler=sampler, collate_fn=collate_fn,
        )

    models_list = []
    sample_g = molgraph_dict[list(molgraph_dict.keys())[0]]
    x_size = sample_g.ndata['h'].shape[1]
    mol_enc_model = MolEnc(params, x_size).to(device)
    models_list.append([mol_enc_model, "mol_enc", False, False, False])
    if params['spec_enc'] == 'MLP_BIN':
        bin_size = int(params['max_mz'] / params['resolution'])
        spec_enc_model = SpecEncMLP_BIN(params, bin_size)
    elif params['spec_enc'] == 'MLP_SIN':
        spec_enc_model = SpecEncMLP_SIN(params)
    elif params['spec_enc'] == 'TFM':
        spec_enc_model = SpecEncTFM(params)
    spec_enc_model = spec_enc_model.to(device)
    models_list.append([spec_enc_model, "spec_enc", False, False, False])
    load_models(params, models_list, device, output)

    if not params['contr_trg'] or no_data:
        return mol_enc_model, spec_enc_model, models_list

    mol_train_model = mol_enc_model
    spec_train_model = spec_enc_model
    if distributed:
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        mol_train_model = DistributedDataParallel(
            mol_enc_model, device_ids=[device_index], output_device=device_index,
        )
        spec_train_model = DistributedDataParallel(
            spec_enc_model, device_ids=[device_index], output_device=device_index,
        )

    parameters = [parameter for model, _, frozen, _, _ in models_list
                  if not frozen for parameter in model.parameters() if parameter.requires_grad]
    model_time = str(int(round(time.time() * 1000)))
    optimizer = torch.optim.Adam([{'params': parameters, 'lr': params['contr_lr']}])
    train_contr_losses = []
    stopper = MyEarlyStopping(
        models_list, model_time, params, output,
        mode='lower', patience=params['early_stopping_patience_contr'],
        filename="early_stopping/pred_" + model_time,
    ) if is_primary else None

    if distributed:
        rank_seed = int(params.get('seed', 42)) + rank
        random.seed(rank_seed)
        np.random.seed(rank_seed)
        torch.manual_seed(rank_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(rank_seed)

    aug_cand_opt = params['aug_cands']
    in_aug_cands = False
    cnt_aug_runs = 0
    resume_path = os.path.join(data_path, 'training_state.pt')
    resume_metadata = {
        'format_version': 1,
        'seed': int(params.get('seed', 42)),
        'world_size': world_size,
        'batch_size_train_contr': int(params['batch_size_train_contr']),
        'batch_size_train_contr_cand': int(params['batch_size_train_contr_cand']),
        'num_epoch_contr': int(params['num_epoch_contr']),
        'contr_temp': float(params['contr_temp']),
        'aug_cands': bool(params['aug_cands']),
    }
    start_epoch = 0
    training_complete = False
    resume_state = None
    if os.path.isfile(resume_path):
        try:
            resume_state = torch.load(
                resume_path, map_location='cpu', weights_only=False,
            )
        except Exception as exc:
            raise RuntimeError(
                'MADGEN epoch checkpoint exists but cannot be read: ' + resume_path
            ) from exc
        if resume_state.get('metadata') != resume_metadata:
            raise RuntimeError(
                'MADGEN 训练续跑配置与已有 epoch checkpoint 不一致（seed/GPU 数/批大小/训练参数）。'
                '请恢复原 GPU 数量和配置，或先移走该 seed 的 training_state.pt 后从头训练。'
            )
        mol_enc_model.load_state_dict(resume_state['mol_model'])
        spec_enc_model.load_state_dict(resume_state['spec_model'])
        optimizer.load_state_dict(resume_state['optimizer'])
        model_time = resume_state['model_time']
        start_epoch = int(resume_state['next_epoch'])
        train_contr_losses = list(resume_state['train_contr_losses'])
        in_aug_cands = bool(resume_state['in_aug_cands'])
        cnt_aug_runs = int(resume_state['cnt_aug_runs'])
        params['aug_cands'] = bool(resume_state['aug_cands_enabled'])
        training_complete = bool(resume_state['training_complete'])
        if is_primary and stopper is not None:
            stopper.model_time = model_time
            stopper.filename = "early_stopping/pred_" + model_time
            stopper.best_score = resume_state['stopper_best_score']
            stopper.counter = int(resume_state['stopper_counter'])
            stopper.early_stop = bool(resume_state['stopper_early_stop'])
        rng_states = resume_state.get('rng_states', [])
        if len(rng_states) != world_size:
            raise RuntimeError(
                'MADGEN epoch checkpoint 的 GPU 数与当前不同；为保持续跑行为，请使用原 GPU 数量。'
            )
        rng_state = rng_states[rank]
        random.setstate(rng_state['python'])
        np.random.set_state(rng_state['numpy'])
        torch.set_rng_state(rng_state['torch_cpu'])
        if torch.cuda.is_available() and rng_state.get('torch_cuda') is not None:
            torch.cuda.set_rng_state(rng_state['torch_cuda'], device=device)
        if is_primary:
            Print(
                'Resuming contrastive training at epoch {} / {} from {}'.format(
                    start_epoch + 1, params['num_epoch_contr'], resume_path,
                ),
                output,
            )

    if is_primary:
        Print("Starting Contrastive Training...", output)
    epoch_range = range(start_epoch, params['num_epoch_contr'])
    if training_complete:
        epoch_range = range(start_epoch, start_epoch)
    for epoch in epoch_range:
        if sampler is not None:
            sampler.set_epoch(epoch)
        if aug_cand_opt and not in_aug_cands:
            if epoch < int(params['num_epoch_contr'] * 0.97):
                params['aug_cands'] = False
            else:
                params['aug_cands'] = True
                in_aug_cands = True
                if is_primary:
                    stopper.best_score = None
                    stopper.counter = 0

        train_contr_loss = 0.0
        train_cand_aug_loss = 0.0
        train_contr_only_loss = 0.0
        for model, *_ in models_list:
            model.train()

        batch_count = 0
        for batch_id, (batch_g, mz_b, int_b, pad, fp_b, lengths, bat_cand_g, sim_l) in enumerate(tqdm(
            train_dl, total=len(train_dl), leave=False, disable=not is_primary,
        )):
            batch_count = batch_id + 1
            batch_g = batch_g.to(device)
            mz_b = mz_b.to(device=device, dtype=torch.float32)
            int_b = int_b.to(device=device, dtype=torch.float32)
            pad = pad.to(device)
            fp_b = fp_b.to(device)
            local_mol_enc = mol_train_model(batch_g, batch_g.ndata['h'])
            local_spec_enc = spec_train_model(mz_b, int_b, pad, lengths)
            if distributed:
                from torch.distributed.nn.functional import all_gather
                mol_for_loss = torch.cat(all_gather(local_mol_enc), dim=0)
                spec_for_loss = torch.cat(all_gather(local_spec_enc), dim=0)
            else:
                mol_for_loss, spec_for_loss = local_mol_enc, local_spec_enc
            loss = contrastive_loss(mol_for_loss, spec_for_loss, params['contr_temp'])
            if params['aug_cands']:
                cnt_aug_runs += 1
                sim_l = [sim.to(device) for sim in sim_l]
                bat_cand_g = bat_cand_g.to(device)
                cand_mol_enc = mol_train_model(bat_cand_g, bat_cand_g.ndata['h'])
                cand_mol_enc = cand_mol_enc.reshape(
                    [local_mol_enc.shape[0], params['batch_size_train_contr_cand'], params['gnn_hidden_dim']]
                )
                loss_cand_aug = augmented_cand_loss_spec(local_spec_enc, cand_mol_enc, sim_l)
                loss_contr = loss
                loss = (1 - params['aug_cands_wt']) * loss + params['aug_cands_wt'] * loss_cand_aug
                train_cand_aug_loss += loss_cand_aug.detach().item()
                train_contr_only_loss += loss_contr.detach().item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            train_contr_loss += loss.detach().item()

        if batch_count == 0:
            raise RuntimeError("MADGEN 对比检索器得到空训练集。")
        train_contr_loss /= batch_count
        if params['aug_cands']:
            train_cand_aug_loss /= batch_count
            train_contr_only_loss /= batch_count
        if distributed:
            reduced = torch.tensor(train_contr_loss, device=device)
            torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
            train_contr_loss = float((reduced / world_size).item())
            if params['aug_cands']:
                reduced_parts = torch.tensor(
                    [train_cand_aug_loss, train_contr_only_loss], device=device,
                )
                torch.distributed.all_reduce(reduced_parts, op=torch.distributed.ReduceOp.SUM)
                train_cand_aug_loss, train_contr_only_loss = (
                    (reduced_parts / world_size).tolist()
                )
        if hasattr(collate_fn, 'cand_molgraph_dict'):
            collate_fn.cand_molgraph_dict = {}

        if is_primary:
            if params['aug_cands']:
                inline_log = (
                    'Epoch {} / {}, train_contr_loss: {:.4f}, '
                    'train_contr_only_loss: {:.4f}, train_cand_aug_loss: {:.4f}'
                ).format(epoch + 1, params['num_epoch_contr'], train_contr_loss,
                         train_contr_only_loss, train_cand_aug_loss)
            else:
                inline_log = 'Epoch {} / {}, train_contr_loss: {:.4f}'.format(
                    epoch + 1, params['num_epoch_contr'], train_contr_loss,
                )
            Print(inline_log, output)
            train_contr_losses.append(train_contr_loss)
            early_stop = stopper.step(train_contr_loss)
            enable_augmented_phase = False
            if early_stop and aug_cand_opt:
                params['aug_cands'] = True
                stopper.best_score = None
                stopper.counter = 0
                in_aug_cands = True
                enable_augmented_phase = True
                early_stop = False
            elif early_stop:
                Print("Saved early stopping model in " + stopper.filename, output)
        else:
            early_stop = False
            enable_augmented_phase = False

        if distributed:
            flags = torch.tensor(
                [int(early_stop), int(enable_augmented_phase)],
                dtype=torch.int32, device=device,
            )
            torch.distributed.broadcast(flags, src=0)
            early_stop, enable_augmented_phase = map(int, flags.tolist())
        if enable_augmented_phase:
            params['aug_cands'] = True
            in_aug_cands = True
        stop_after_epoch = bool(early_stop)
        if cnt_aug_runs == 15:
            if is_primary:
                Print("Saved early stopping model in " + stopper.filename, output)
            stop_after_epoch = True

        local_rng_state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state(device).cpu()
            if torch.cuda.is_available() else None,
        }
        if distributed:
            rng_states = [None for _ in range(world_size)]
            torch.distributed.all_gather_object(rng_states, local_rng_state)
        else:
            rng_states = [local_rng_state]

        checkpoint_error = None
        if is_primary:
            checkpoint = {
                'metadata': resume_metadata,
                'model_time': model_time,
                'next_epoch': epoch + 1,
                'train_contr_losses': train_contr_losses,
                'in_aug_cands': in_aug_cands,
                'cnt_aug_runs': cnt_aug_runs,
                'aug_cands_enabled': bool(params['aug_cands']),
                'stopper_best_score': stopper.best_score,
                'stopper_counter': stopper.counter,
                'stopper_early_stop': stopper.early_stop,
                'training_complete': stop_after_epoch or epoch + 1 >= params['num_epoch_contr'],
                'mol_model': mol_enc_model.state_dict(),
                'spec_model': spec_enc_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'rng_states': rng_states,
            }
            temporary_path = resume_path + '.tmp'
            try:
                torch.save(checkpoint, temporary_path)
                os.replace(temporary_path, resume_path)
            except Exception as exc:
                checkpoint_error = '{}: {}'.format(type(exc).__name__, exc)
        if distributed:
            checkpoint_status = [checkpoint_error]
            torch.distributed.broadcast_object_list(checkpoint_status, src=0)
            checkpoint_error = checkpoint_status[0]
        if checkpoint_error:
            raise RuntimeError('Could not save MADGEN epoch checkpoint: ' + checkpoint_error)
        if stop_after_epoch:
            break

    if is_primary:
        save_all_models(params, models_list, model_time + "_last", output)
        set_saved_best_model_names(params, models_list, model_time)
        plt.figure()
        plt.plot(train_contr_losses)
        plt.ylim([0, max(train_contr_losses)])
        plt.legend(['train'], loc='upper left')
        plt.title('Loss')
        plt.savefig("logs/train_contr_losses_" + str(model_time) + ".png")
        Print("created loss graph in logs/train_contr_losses_" + str(model_time) + ".png", output)

    return mol_enc_model, spec_enc_model, models_list
