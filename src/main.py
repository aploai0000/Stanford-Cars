from configs.configs import load_config
from engine import fit, feature_extractor, evaluate
from transforms import build_eval_transform, build_train_transform, mix_up_data
from reproducibility import seed_everything
from data import  data_loader, random_split, Data, full_train, val_size, train_size, test
from model import model_train_feature_extraction, model_train_partial_fine_tuning, config_prameters, count_prameters, freeze_head, unfreeze_head
from dataclasses import replace
from dataclasses import asdict
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
import torch
try:
    from .run_manager import create_run_dir, save_run_config
except ImportError:
    from run_manager import create_run_dir, save_run_config

def configs_loader():
    project_root = Path(__file__).resolve().parents[1]
    config = load_config(project_root / "configs" / "config.json")
    return config

def main():
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    configs = configs_loader()
    project_root = Path(__file__).resolve().parents[1]
    run_dir = create_run_dir(project_root)
    save_run_config(run_dir, asdict(configs))
    checkpoint_root = run_dir / "checkpoints"
    seed_everything(configs.seed)
    full_fine_tuning = config_prameters(configs.strategy, configs.num_classes).to(device)
    feature_extraction = config_prameters(replace(configs, strategy="feature extraction"), configs.num_classes).to(device)
    partial_fine_tuning = config_prameters(replace(configs, strategy="partial fine tuning"), configs.num_classes).to(device)
    baseline = config_prameters(replace(configs, strategy="baseline"), configs.num_classes).to(device)
    count1 = count_prameters(full_fine_tuning)
    count2 = count_prameters(partial_fine_tuning)
    count3 = count_prameters(feature_extraction)
    count4 = count_prameters(baseline)
    print(f"baseline total trainble prameters is: {count4}")
    print(f"feature extraction total trainble prameters is: {count3}")
    print(f"partial fine tuning total trainble prameters is: {count2}")
    print(f"full fine tuning total trainble prameters is: {count1}")
    train_transform = build_train_transform()
    eval_transform = build_eval_transform()
    train_row, val_row = random_split(full_train, train_size, val_size, configs.seed)
    train_d = Data(train_row, train_transform)
    val_d = Data(val_row, eval_transform)
    train = data_loader(train_d, configs.batch_size, configs.train_suffel)
    val = data_loader(val_d, configs.batch_size, configs.val_suffel)
    test = data_loader(test, configs.batch_size, configs.test_shuffel)
    freeze_head(feature_extraction)
    train_cached = feature_extractor(feature_extraction, device, train, configs.batch_size, configs.train_suffel)
    val_cached = feature_extractor(feature_extraction, device, val, configs.batch_size, configs.val_suffel)
    test_cached = feature_extractor(feature_extraction, device, test, configs.batch_size, configs.test_shuffel)
    unfreeze_head(feature_extraction,configs.num_classes)
    group1 = (list(full_fine_tuning.conv1.parameters())+
          list(full_fine_tuning.bn1.parameters())+
          list(full_fine_tuning.layer1.parameters()))
    loss_fn = nn.CrossEntropyLoss()
    optimizer_fft = torch.optim.Adam([
        {
            "params": group1,
            "lr": 1e-6
        },
        {
            "params": full_fine_tuning.layer2.prameters(),
            "lr": 3e-6
        },
        {
            "params": full_fine_tuning.layer3.prameters(),
            "lr": 1e-5
        },
        {
            "params": full_fine_tuning.layer4.prameters(),
            "lr": 3e-5
        },
        {
            "params": full_fine_tuning.fc.prameters(),
            "lr": 1e-4
        }
    ], weight_decay=1e-4)
    scheduler_fft = ReduceLROnPlateau(optimizer_fft, configs.mode, configs.factor, configs.pin)

    optimizer_pft = torch.optim.Adam([
        {
            "params": partial_fine_tuning.layer4.prameters(),
            "lr": 3e-5
        },
                {
            "params": partial_fine_tuning.fc.prameters(),
            "lr": 1e-4
        }
    ], weight_decay=1e-4)

    scheduler_pft = ReduceLROnPlateau(optimizer_pft, configs.mode, configs.factor, configs.pin)

    optimizer_fe = torch.optim.Adam(feature_extraction.fc.prameters(), lr=1e-4)
    scheduler_fe = ReduceLROnPlateau(optimizer_fe, configs.mode, configs.factor, configs.pin)

    optimizer = torch.optim.Adam(baseline, 1e-4)
    scheduler = ReduceLROnPlateau(optimizer, configs.mode, configs.factor, configs.pin)

    full_fine_tuning_results = fit(full_fine_tuning, device, train, val, loss_fn, optimizer_fft, configs.epochs, min_delta=configs.min_delta, patience=configs.patience,
                                   mix_up_fn=mix_up_data, alpha=configs.alpha, scheduler=scheduler_fft,
                                   checkpoint_dir=checkpoint_root / "full_fine_tuning")

    partial_fine_tuning_results = fit(partial_fine_tuning, device, train, val, loss_fn, optimizer_pft, configs.epochs, min_delta=configs.min_delta, patience=configs.patience,
                                   mix_up_fn=mix_up_data, alpha=configs.alpha, scheduler=scheduler_pft, custom_train=model_train_partial_fine_tuning,
                                   checkpoint_dir=checkpoint_root / "partial_fine_tuning")

    feature_extraction_results = fit(feature_extraction, device, train_cached, val_cached, loss_fn, optimizer_fe, configs.epochs, min_delta=configs.min_delta, patience=configs.patience,
                                   mix_up_fn=mix_up_data, alpha=configs.alpha, scheduler=scheduler_fe, custom_train=model_train_feature_extraction, caching=True,
                                   checkpoint_dir=checkpoint_root / "feature_extraction")

    baseline_results = fit(baseline, device, train, val, loss_fn, optimizer, configs.epochs, min_delta=configs.min_delta, patience=configs.patience,
                                   mix_up_fn=mix_up_data, alpha=configs.alpha, scheduler=scheduler,
                                   checkpoint_dir=checkpoint_root / "baseline")

    full_fine_tuning_results_test = evaluate(full_fine_tuning, device, test, loss_fn, False)
    partial_fine_tuning_results_test = evaluate(partial_fine_tuning, device, test, loss_fn, False)
    feature_extraction_results_test = evaluate(feature_extraction, device, test_cached, loss_fn, True)
    baseline_results_test = evaluate(baseline, device, test, loss_fn, False)
    final_result = {
        "full_fine_tuning": full_fine_tuning_results,
        "partial_fine_tuning": partial_fine_tuning_results,
        "feature_extraction": feature_extraction_results,
        "baseline": baseline_results,
        "full_fine_tuning_test": full_fine_tuning_results_test,
        "partial_fine_tuning_test": partial_fine_tuning_results_test,
        "feature_extraction_test": feature_extraction_results_test,
        "baseline_test": baseline_results_test
    }
    return final_result

if "__main__" == __name__:
    print(main())
