#!/usr/bin/env python3
"""
Ablation study script - runs all experiment configurations sequentially
"""

import sys
import argparse
import time
from pathlib import Path
import subprocess
import pandas as pd
import yaml
import json
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import get_project_root, setup_logging, save_json


def run_command(cmd: list, cwd: Path = None) -> tuple:
    """Run shell command and return success status and output"""
    try:
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(
            cmd, 
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=7200  # 2 hour timeout
        )
        
        success = result.returncode == 0
        output = result.stdout + result.stderr
        
        return success, output
        
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, f"Command failed: {e}"


def run_experiment(config_file: Path, project_root: Path, 
                  train_args: dict = None, eval_args: dict = None) -> dict:
    """Run single experiment (train + eval)"""
    
    # Load config to get experiment name
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    exp_name = config['experiment_name']
    print(f"\n{'='*60}")
    print(f"🚀 RUNNING EXPERIMENT: {exp_name}")
    print(f"📋 Config: {config_file}")
    print(f"{'='*60}")
    
    experiment_result = {
        'experiment_name': exp_name,
        'config_file': str(config_file),
        'start_time': datetime.now().isoformat(),
        'train_success': False,
        'eval_success': False,
        'train_time': 0.0,
        'eval_time': 0.0,
        'weights_path': None,
        'metrics': {},
        'errors': []
    }
    
    try:
        # 1. Training phase
        print(f"🏋️  Phase 1: Training {exp_name}...")
        train_start = time.time()
        
        train_cmd = [
            sys.executable, 'scripts/train.py',
            '--config', str(config_file)
        ]
        
        # Add additional training arguments
        if train_args:
            for key, value in train_args.items():
                train_cmd.extend([f'--{key}', str(value)])
        
        train_success, train_output = run_command(train_cmd, project_root)
        train_time = time.time() - train_start
        
        experiment_result['train_success'] = train_success
        experiment_result['train_time'] = train_time
        
        if not train_success:
            experiment_result['errors'].append(f"Training failed: {train_output}")
            return experiment_result
        
        print(f"✅ Training completed in {train_time:.1f}s")
        
        # Find weights file
        runs_dir = project_root / "runs" 
        exp_dirs = list(runs_dir.glob(f"{exp_name}*"))
        
        if not exp_dirs:
            experiment_result['errors'].append("No experiment directory found after training")
            return experiment_result
        
        # Use the most recent experiment directory
        exp_dir = sorted(exp_dirs, key=lambda x: x.stat().st_mtime)[-1]
        weights_path = exp_dir / "weights" / "best.pt"
        
        if not weights_path.exists():
            experiment_result['errors'].append(f"Best weights not found: {weights_path}")
            return experiment_result
        
        experiment_result['weights_path'] = str(weights_path)
        
        # 2. Evaluation phase
        print(f"📊 Phase 2: Evaluating {exp_name}...")
        eval_start = time.time()
        
        data_yaml = project_root / config['data']['path']
        
        eval_cmd = [
            sys.executable, 'scripts/eval.py',
            '--weights', str(weights_path),
            '--data', str(data_yaml),
            '--output', str(exp_dir),
            '--save_json'
        ]
        
        # Add additional evaluation arguments
        if eval_args:
            for key, value in eval_args.items():
                eval_cmd.extend([f'--{key}', str(value)])
        
        eval_success, eval_output = run_command(eval_cmd, project_root)
        eval_time = time.time() - eval_start
        
        experiment_result['eval_success'] = eval_success
        experiment_result['eval_time'] = eval_time
        
        if not eval_success:
            experiment_result['errors'].append(f"Evaluation failed: {eval_output}")
            return experiment_result
        
        print(f"✅ Evaluation completed in {eval_time:.1f}s")
        
        # Load evaluation metrics
        metrics_file = exp_dir / "metrics_summary.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                experiment_result['metrics'] = json.load(f)
        
        experiment_result['end_time'] = datetime.now().isoformat()
        
        print(f"🎉 Experiment {exp_name} completed successfully!")
        
        # Print key metrics
        if experiment_result['metrics']:
            metrics = experiment_result['metrics']
            print(f"   mAP@0.5:0.95: {metrics.get('mAP@0.5:0.95', 0):.4f}")
            print(f"   mAP@0.5:     {metrics.get('mAP@0.5', 0):.4f}")
            print(f"   FPS:         {metrics.get('fps', 0):.2f}")
            print(f"   Parameters:  {metrics.get('total_params', 0):,}")
        
        return experiment_result
        
    except Exception as e:
        experiment_result['errors'].append(f"Unexpected error: {e}")
        experiment_result['end_time'] = datetime.now().isoformat()
        return experiment_result


def create_comparison_table(results: list, output_dir: Path):
    """Create comparison table from all experiment results"""
    
    # Prepare data for DataFrame
    comparison_data = []
    
    for result in results:
        if result['eval_success'] and result['metrics']:
            metrics = result['metrics']
            
            row = {
                'Experiment': result['experiment_name'],
                'Status': '✅ Success' if result['train_success'] and result['eval_success'] else '❌ Failed',
                'mAP@0.5:0.95': metrics.get('mAP@0.5:0.95', 0),
                'mAP@0.5': metrics.get('mAP@0.5', 0),
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1-Score': metrics.get('f1_score', 0),
                'FPS': metrics.get('fps', 0),
                'Parameters': metrics.get('total_params', 0),
                'Model Size (MB)': metrics.get('model_size_mb', 0),
                'Train Time (min)': result['train_time'] / 60,
                'Eval Time (min)': result['eval_time'] / 60,
                'Weights Path': result.get('weights_path', 'N/A')
            }
        else:
            # Failed experiment
            row = {
                'Experiment': result['experiment_name'],
                'Status': '❌ Failed',
                'mAP@0.5:0.95': 0,
                'mAP@0.5': 0,
                'Precision': 0,
                'Recall': 0,
                'F1-Score': 0,
                'FPS': 0,
                'Parameters': 0,
                'Model Size (MB)': 0,
                'Train Time (min)': result['train_time'] / 60,
                'Eval Time (min)': result['eval_time'] / 60,
                'Weights Path': 'N/A',
                'Errors': '; '.join(result.get('errors', []))
            }
        
        comparison_data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(comparison_data)
    
    # Save as CSV
    csv_path = output_dir / 'ablation_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"📊 Comparison table saved: {csv_path}")
    
    # Save as formatted markdown
    md_path = output_dir / 'ablation_results.md'
    with open(md_path, 'w') as f:
        f.write("# YOLOv8 Ablation Study Results\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Success summary
        successful_exps = sum(1 for r in results if r['train_success'] and r['eval_success'])
        f.write(f"**Summary:** {successful_exps}/{len(results)} experiments completed successfully\n\n")
        
        # Main results table
        f.write("## Results Comparison\n\n")
        f.write(df.to_markdown(index=False, floatfmt='.4f'))
        f.write("\n\n")
        
        # Error details for failed experiments
        failed_results = [r for r in results if not (r['train_success'] and r['eval_success'])]
        if failed_results:
            f.write("## Failed Experiments\n\n")
            for result in failed_results:
                f.write(f"### {result['experiment_name']}\n")
                f.write(f"- Train Success: {result['train_success']}\n")
                f.write(f"- Eval Success: {result['eval_success']}\n")
                if result['errors']:
                    f.write("- Errors:\n")
                    for error in result['errors']:
                        f.write(f"  - {error}\n")
                f.write("\n")
    
    print(f"📝 Markdown report saved: {md_path}")
    
    return df


def main():
    """Main ablation study function"""
    parser = argparse.ArgumentParser(description="Run YOLOv8 ablation study")
    parser.add_argument(
        '--configs',
        nargs='+',
        default=['baseline.yaml', 'bifpn.yaml', 'bifpn_eca.yaml', 'ghostnet.yaml'],
        help='Configuration files to run (default: all main configs)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Training/evaluation device: auto/cpu/mps/0/1/2...'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs for all experiments (overrides config)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size for all experiments (overrides config)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='runs/ablation',
        help='Output directory for ablation results'
    )
    parser.add_argument(
        '--continue_on_error',
        action='store_true',
        help='Continue running other experiments if one fails'
    )
    
    args = parser.parse_args()
    
    # Setup
    project_root = get_project_root()
    output_dir = project_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_file = output_dir / 'ablation.log'
    setup_logging(log_file)
    
    print(f"🚀 Starting YOLOv8 Ablation Study")
    print(f"📁 Output directory: {output_dir}")
    print(f"🔧 Configurations: {args.configs}")
    
    # Prepare command line arguments
    train_args = {'device': args.device}
    eval_args = {'device': args.device}
    
    if args.epochs is not None:
        train_args['epochs'] = args.epochs
    
    if args.batch_size is not None:
        train_args['batch_size'] = args.batch_size
    
    # Run experiments
    results = []
    total_start_time = time.time()
    
    for config_name in args.configs:
        config_path = project_root / 'configs' / config_name
        
        if not config_path.exists():
            print(f"⚠️  Config file not found: {config_path}")
            continue
        
        try:
            result = run_experiment(config_path, project_root, train_args, eval_args)
            results.append(result)
            
            # Stop if experiment failed and continue_on_error is False
            if not (result['train_success'] and result['eval_success']) and not args.continue_on_error:
                print(f"❌ Experiment {result['experiment_name']} failed. Stopping ablation study.")
                break
                
        except KeyboardInterrupt:
            print(f"\n⚠️  Ablation study interrupted by user")
            break
        except Exception as e:
            print(f"❌ Unexpected error running {config_name}: {e}")
            if not args.continue_on_error:
                break
    
    total_time = time.time() - total_start_time
    
    # Save detailed results
    ablation_results = {
        'start_time': datetime.now().isoformat(),
        'total_time': total_time,
        'configurations': args.configs,
        'settings': {
            'device': args.device,
            'epochs': args.epochs,
            'batch_size': args.batch_size
        },
        'results': results
    }
    
    results_file = output_dir / 'ablation_results.json'
    save_json(ablation_results, results_file)
    print(f"\n📊 Detailed results saved: {results_file}")
    
    # Create comparison table
    if results:
        df = create_comparison_table(results, output_dir)
        
        # Print summary
        print(f"\n{'='*80}")
        print(f"🎯 ABLATION STUDY SUMMARY")
        print(f"{'='*80}")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Experiments completed: {len(results)}")
        
        successful_results = [r for r in results if r['train_success'] and r['eval_success']]
        if successful_results:
            print(f"Successful experiments: {len(successful_results)}")
            
            # Find best experiment by mAP@0.5:0.95
            best_result = max(successful_results, key=lambda x: x['metrics'].get('mAP@0.5:0.95', 0))
            print(f"\n🏆 Best experiment: {best_result['experiment_name']}")
            print(f"   mAP@0.5:0.95: {best_result['metrics']['mAP@0.5:0.95']:.4f}")
            print(f"   mAP@0.5:     {best_result['metrics']['mAP@0.5']:.4f}")
            print(f"   FPS:         {best_result['metrics']['fps']:.2f}")
        
        failed_results = [r for r in results if not (r['train_success'] and r['eval_success'])]
        if failed_results:
            print(f"Failed experiments: {len(failed_results)}")
            for result in failed_results:
                print(f"   - {result['experiment_name']}: {'; '.join(result['errors'])}")
    
    print(f"\n✅ Ablation study completed!")
    print(f"📁 All results saved to: {output_dir}")
    
    return 0 if results else 1


if __name__ == "__main__":
    exit(main())
