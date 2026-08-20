import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pulse.config import ABLATION_VARIANTS, HSI_TASKS, PAPER_ABLATIONS, SUPPLIED_ABLATIONS, TARGETED_TASKS, TARGETED_VARIANTS


ROOT = Path(__file__).resolve().parent


def _set_threads(num_threads, num_interop_threads):
    if num_threads is None and num_interop_threads is None:
        return
    import torch
    if num_threads is not None:
        torch.set_num_threads(int(num_threads))
    if num_interop_threads is not None:
        torch.set_num_interop_threads(int(num_interop_threads))


def _override_split_seed(config, seed):
    for split in config.get('dataset', {}).values():
        if isinstance(split, dict):
            params = split.get('params')
            if isinstance(params, dict) and 'split_seed' in params:
                params['split_seed'] = int(seed)


def _train_hsi(args):
    from pulse.config import get_ablation_config, get_hsi_config, get_targeted_config
    from pulse.hsi.trainer import PULSETrainer
    from pulse.hsi.utils import set_random_seed

    _set_threads(args.threads, args.interop_threads)
    if args.experiment == 'main':
        config = get_hsi_config(args.task)
    elif args.experiment == 'targeted':
        config = get_targeted_config(args.task, args.variant)
    else:
        config = get_ablation_config(args.task, args.variant)
    set_random_seed(args.seed)
    _override_split_seed(config, args.seed)
    config['meta']['random_seed'] = args.seed
    config['trainer']['params']['max_iters'] = args.epochs
    if args.save_path:
        config['meta']['save_path'] = args.save_path
    trainer = PULSETrainer(**config)
    trainer.run(validation=True)


def _child_command(experiment, task, variant, args):
    command = [
        sys.executable,
        str(ROOT / 'run.py'),
        '_hsi-task',
        '--experiment',
        experiment,
        '--task',
        task,
        '--seed',
        str(args.seed),
        '--epochs',
        str(args.epochs),
        '--threads',
        str(args.threads),
        '--interop-threads',
        str(args.interop_threads),
    ]
    if variant:
        command.extend(['--variant', variant])
    if args.save_path:
        command.extend(['--save-path', args.save_path])
    return command


def _run_parallel(specs, args):
    def run_one(spec):
        experiment, task, variant = spec
        label = task if variant is None else f'{task}:{variant}'
        print(f'[PULSE] {label} seed={args.seed} epochs={args.epochs}', flush=True)
        subprocess.run(_child_command(experiment, task, variant, args), cwd=ROOT, check=True)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        futures = [executor.submit(run_one, spec) for spec in specs]
        for future in futures:
            future.result()


def _compare_hsi(log_root, output_dir):
    subprocess.run(
        [sys.executable, str(ROOT / 'compare_hsi.py'), '--log-root', log_root, '--out-dir', output_dir],
        cwd=ROOT,
        check=True,
    )


def _run_hsi(args):
    _run_parallel([('main', task, None) for task in args.tasks], args)
    if not args.skip_compare:
        _compare_hsi(args.save_path or 'results/hsi', 'results/hsi_comparison')


def _run_targeted(args):
    specs = [('targeted', task, variant) for task in args.tasks for variant in args.variants]
    _run_parallel(specs, args)
    if not args.skip_compare:
        _compare_hsi(args.save_path or 'results/hsi_targeted', 'results/hsi_targeted_comparison')
        subprocess.run([sys.executable, str(ROOT / 'summarize_targeted.py')], cwd=ROOT, check=True)


def _run_ablation(args):
    focused = PAPER_ABLATIONS if args.scope == 'paper' else SUPPLIED_ABLATIONS
    if args.all:
        tasks = sorted({task for task, _ in focused})
        pairs = [(task, variant) for task in tasks for variant in ABLATION_VARIANTS]
    else:
        pairs = list(focused)
    _run_parallel([('ablation', task, variant) for task, variant in pairs], args)
    if not args.skip_compare:
        _compare_hsi(args.save_path or 'results/hsi_ablation', 'results/hsi_ablation_comparison')
        subprocess.run(
            [
                sys.executable,
                str(ROOT / 'plot_ablation.py'),
                '--detail-csv',
                'results/hsi_ablation_comparison/pulse_hsi_uav_detail.csv',
                '--out-dir',
                'results/hsi_ablation_plots',
                '--scope',
                args.scope,
            ],
            cwd=ROOT,
            check=True,
        )


def _run_cifar(args):
    from pulse.cifar.trainer import PULSETrainer
    from pulse.config import get_cifar10_config

    config = get_cifar10_config()
    config['meta']['random_seed'] = args.seed
    config['trainer']['max_epochs'] = args.epochs
    if args.save_path:
        config['meta']['log_root'] = args.save_path
    PULSETrainer(config).run()
    if not args.skip_compare:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / 'compare_cifar.py'),
                '--log-root',
                args.save_path or 'results/cifar10',
                '--out-dir',
                'results/cifar10_comparison',
            ],
            cwd=ROOT,
            check=True,
        )


def _common(parser, epochs):
    parser.add_argument('--seed', type=int, default=2333)
    parser.add_argument('--epochs', type=int, default=epochs)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--interop-threads', type=int, default=1)
    parser.add_argument('--save-path')
    parser.add_argument('--skip-compare', action='store_true')


def parse_args():
    parser = argparse.ArgumentParser(prog='run.py')
    subparsers = parser.add_subparsers(dest='command', required=True)

    hsi = subparsers.add_parser('hsi')
    _common(hsi, 500)
    hsi.add_argument('--tasks', nargs='*', choices=HSI_TASKS, default=list(HSI_TASKS))
    hsi.set_defaults(handler=_run_hsi)

    targeted = subparsers.add_parser('hsi-targeted')
    _common(targeted, 500)
    targeted.add_argument('--tasks', nargs='*', choices=TARGETED_TASKS, default=list(TARGETED_TASKS))
    targeted.add_argument('--variants', nargs='*', choices=TARGETED_VARIANTS, default=list(TARGETED_VARIANTS))
    targeted.set_defaults(handler=_run_targeted)

    ablation = subparsers.add_parser('hsi-ablation')
    _common(ablation, 500)
    ablation.add_argument('--scope', choices=('paper', 'supplied'), default='paper')
    ablation.add_argument('--all', action='store_true')
    ablation.set_defaults(handler=_run_ablation)

    cifar = subparsers.add_parser('cifar10')
    cifar.add_argument('--seed', type=int, default=2333)
    cifar.add_argument('--epochs', type=int, default=200)
    cifar.add_argument('--save-path')
    cifar.add_argument('--skip-compare', action='store_true')
    cifar.set_defaults(handler=_run_cifar)

    task = subparsers.add_parser('_hsi-task')
    task.add_argument('--experiment', choices=('main', 'targeted', 'ablation'), required=True)
    task.add_argument('--task', choices=HSI_TASKS, required=True)
    task.add_argument('--variant')
    task.add_argument('--seed', type=int, required=True)
    task.add_argument('--epochs', type=int, required=True)
    task.add_argument('--threads', type=int)
    task.add_argument('--interop-threads', type=int)
    task.add_argument('--save-path')
    task.set_defaults(handler=_train_hsi)
    return parser.parse_args()


if __name__ == '__main__':
    arguments = parse_args()
    os.chdir(ROOT)
    arguments.handler(arguments)
