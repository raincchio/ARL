"""One SWE checkpoint per subprocess, driven by the ARM-derived eval service."""
import asyncio
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
import uuid
from types import SimpleNamespace

from arl.experiments.artifacts import write_json
from arl.experiments import eval_defaults
from arl.utils.eval_io import published_checkpoints, saved_result, storage_error, write_result
from arl.utils.ml_log import warn_on_write_error

logger = logging.getLogger(__name__)
INFRA_RETRY_PERCENT = 20


def _infra_retry_percent():
    raw = os.environ.get('ARL_EVAL_INFRA_RETRY_PERCENT', '').strip()
    return int(raw) if raw else INFRA_RETRY_PERCENT


def _wandb_run(spec, run):
    project = spec.get('wandb_project')
    if not project:
        return None
    try:
        import wandb
        name = f"{spec.get('wandb_name') or run.name}-eval"
        rid = 'aev-' + hashlib.sha1(str(run.resolve()).encode()).hexdigest()[:12]
        kwargs = dict(project=project, name=name, id=rid, resume='allow',
            dir=str(run/'async_eval'), config={'train_run': str(run.resolve()),
                'async_eval': True, 'args': spec.get('launch_args', {})})
        proxy = os.environ.get('KERNEL_RL_WANDB_PROXY', 'http://10.0.134.70:10809').strip()
        if proxy:
            kwargs['settings'] = wandb.Settings(http_proxy=proxy, https_proxy=proxy)
        return wandb.init(**kwargs)
    except Exception as exc:
        logger.warning('[async_eval] wandb init failed (%s); metrics.jsonl only', exc)
        return None


def upload_wandb_result(run, row):
    """ARM-style separate evaluation run; upload errors never invalidate scores."""
    spec = json.loads((run/'async_eval/spec.json').read_text())
    wb = _wandb_run(spec, run)
    if wb is None:
        return False
    uploaded = False
    try:
        if row['step'] < wb.step:
            logger.warning('[async_eval] wandb is at step %s > %s; re-evaluation stays in metrics.jsonl',
                           wb.step, row['step'])
            return False
        metrics = {k: v for k, v in row.items()
                   if k.startswith(('eval/', 'time/')) and k != 'eval/correct_rate'}
        metrics.update(checkpoint=row['checkpoint'], batch=row['batch'])
        wb.log(metrics, step=row['step'])
        uploaded = True
    except Exception as exc:
        logger.warning('[async_eval] wandb log failed (ignored): %s', exc)
    finally:
        try:
            wb.finish()
        except Exception as exc:
            logger.warning('[async_eval] wandb finish failed (ignored): %s', exc)
            uploaded = False
    return uploaded


def publish_spec(args, run, configs):
    from script.swe10 import write_fixed, task_selection
    out=run/'async_eval';out.mkdir(exist_ok=True)
    train_count = task_selection(args)["count"]
    if train_count <= 0:
        train_count = sum(1 for line in (run/'tasks.private.jsonl').read_text().splitlines() if line.strip())
    launch_args=dict(model=args.model,harness=args.harness,eval_samples=args.eval_samples,eval_async=True)
    if not getattr(args,'eval_save_trajectories',True):
        launch_args['eval_save_trajectories']=False
    spec=dict(schema='arl.swe10.async_eval.v1',baseline_requested=args.eval_at_start or args.phase=='baseline',
        eval_every=args.eval_every,expected_batches=(train_count*args.epochs+args.batch_size-1)//args.batch_size,
        keep_best_checkpoints=int(getattr(args,'keep_best_checkpoints',0) or 0),
        baseline=configs['baseline'],evaluation=configs['evaluate'],
        sampler_tp=args.eval_tp,
        wandb_project=configs['train']['train']['options'].get('wandb_project'),
        wandb_name=configs['train']['train']['options'].get('wandb_name'),
        launch_args=launch_args,
        tasks_sha256=hashlib.sha256((run/'tasks.private.jsonl').read_bytes()).hexdigest(),
        evaluation_tasks_file=task_selection(args,True)['file'],
        evaluation_tasks_sha256=hashlib.sha256((run/task_selection(args,True)['file']).read_bytes()).hexdigest())
    # Freeze evaluation semantics, like ARM async_eval/spec.json. Device selection
    # belongs to the evaluator; no GPU startup happens on the training machine.
    write_fixed(out/'spec.json',spec,overwrite=bool(getattr(args,'overwrite',False)))
    return spec


def read_checkpoint(run, name):
    records = published_checkpoints(run/'train/checkpoints.jsonl')
    if name not in records:raise ValueError(f'checkpoint {name} has not been published')
    record=records[name]
    weights=Path(record['sampler_path'])
    if not weights.is_absolute():weights=Path(__file__).resolve().parents[2]/weights
    if not (weights/'config.json').is_file():raise ValueError(f'published checkpoint is not visible: {weights}')
    return str(weights),int(record['batch'])


def evaluation_config(run, name, spec, output):
    config=copy.deepcopy(spec['baseline'] if name=='base' else spec['evaluation'])
    options=config['evaluate']['options']
    options.setdefault('eval_task_concurrency', eval_defaults.TASK_CONCURRENCY)
    # Default async evaluation to saving full trajectories even for legacy specs
    # that inherited save_trajectories=False from training, unless explicitly disabled.
    env_save = os.environ.get('ARL_EVAL_SAVE_TRAJECTORIES', '').strip().lower()
    if env_save in ('0', 'false', 'no'):
        options['save_trajectories'] = False
    elif env_save in ('1', 'true', 'yes'):
        options['save_trajectories'] = True
    elif spec.get('launch_args', {}).get('eval_save_trajectories') is not False:
        options['save_trajectories'] = True
    # Older SWE specs omitted the format weight and forced the thinking cost to zero.
    if 'format_reward_weight' not in options and (run/'train.json').is_file():
        train_options=json.loads((run/'train.json').read_text())['train']['options']
        for key, default in (
            ('format_reward_weight', 0),
            ('think_cost_lambda', 0),
            ('think_cost_free_tokens', 0),
            ('think_cost_cap', 0.0),
            ('think_cost_correct_only', False),
        ):
            options[key]=train_options.get(key, default)
    batch=0
    if name!='base':
        weights,batch=read_checkpoint(run,name)
        config['models']['policy']['name']=weights
    config['evaluate']['output_dir']=str(output)
    # A token path may differ across machines; secret values never enter spec.
    if os.environ.get('SWE_EVAL_TOKEN_FILE'):
        config['evaluate']['options']['swe_token_file']=os.environ['SWE_EVAL_TOKEN_FILE']
    return config,batch


def finish_result(run,name,batch,output,report,elapsed,weights=None):
    out=run/'async_eval'
    metrics_path=out/'metrics.jsonl'
    row=dict(checkpoint=name,batch=batch,step=max(0,batch-1),
        **{'eval/reward_mean':report['reward_mean'], 'eval/resolved_rate':report['resolved_rate'],
           'eval/mean_pass_at_1':report['mean_pass_at_1'],
           'eval/pass_at_1_std':report['pass_at_1_std'],
           'eval/pass_any_rate':report['tasks_solved_in_k']/len(report['per_task']) if report['scored'] else None,
           'eval/trajectories_scored':report['scored'], 'eval/trajectories_dropped':report['dropped'],
           'eval/infra_errors':report['infra_errors'],
           'eval/infra_error_rate':report['infra_errors']/report['attempts'],
           'time/eval':elapsed},
        evaluation_dir=str(output))
    row['weights'] = str(weights) if weights is not None else None
    upload_wandb_result(run, row)
    write_result(metrics_path, row)
    _publish_done(run, name, row)
    return row


def _publish_done(run, name, row):
    out = run/'async_eval'
    (out/'done').mkdir(exist_ok=True)
    # Publish done only after artifacts and metrics have completed.
    write_json(out/'done'/name,row)
    spec=json.loads((out/'spec.json').read_text())
    keep_best_n = int(spec.get('keep_best_checkpoints', 0) or 0)
    if keep_best_n > 0:
        from arl.utils import checkpoint_utils
        with warn_on_write_error(run/'train/checkpoints'):
            checkpoint_utils.prune_heldout_keep_best_and_latest(run, keep_best_n=keep_best_n)
    if spec['baseline_requested'] and (out/'done/base').exists() and (out/'done/final').exists():
        from script.swe10 import compare
        with warn_on_write_error(run/'comparison.json'):
            compare(SimpleNamespace(**spec['launch_args']),run)


def _check_and_finish(run, name, batch, attempt, spec, elapsed, weights, *, max_infra_percent=None):
    from script.swe10 import evaluation_report
    manifest = json.loads((run/'tasks.json').read_text())
    ids = manifest.get('evaluation_instance_ids', manifest['instance_ids'])
    report = evaluation_report(attempt, ids, spec['launch_args']['eval_samples'])
    threshold = _infra_retry_percent() if max_infra_percent is None else int(max_infra_percent)
    if report['infra_errors'] * 100 >= threshold * report['attempts']:
        raise RuntimeError(f"{name}: {report['infra_errors']}/{report['attempts']} trajectories had infra_error "
                           f"(retry threshold {threshold}%)")
    if report['dropped']:
        logger.warning('[async_eval] %s completed with %d scored and %d dropped trajectories',
                       name, report['scored'], report['dropped'])
    return finish_result(run, name, batch, attempt, report, elapsed, weights)


def finalize_attempt(run, name, attempt, elapsed=0.0, *, max_infra_percent=None):
    run = Path(run).resolve()
    attempt = Path(attempt)
    out = run/'async_eval'
    spec = json.loads((out/'spec.json').read_text())
    config, batch = evaluation_config(run, name, spec, attempt)
    weights = config['models']['policy']['name']
    return _check_and_finish(run, name, batch, attempt, spec, elapsed, weights,
                             max_infra_percent=max_infra_percent)


def finalize_latest_attempt(run, name, *, min_mtime=0.0, elapsed=0.0, max_infra_percent=None):
    run = Path(run).resolve()
    results_dir = run/'async_eval'/'results'/name
    if not results_dir.is_dir():
        return None
    candidates = []
    for child in results_dir.iterdir():
        mf = child/'manifest.json'
        if not mf.is_file():
            continue
        try:
            mtime = mf.stat().st_mtime
            if mtime < min_mtime:
                continue
            if json.loads(mf.read_text()).get('status') != 'complete':
                continue
        except Exception:
            continue
        candidates.append((mtime, child))
    for _, attempt in sorted(candidates, reverse=True):
        try:
            return finalize_attempt(run, name, attempt, elapsed=elapsed,
                                    max_infra_percent=max_infra_percent)
        except Exception as exc:
            logger.info('[async_eval] could not finalize %s/%s (%s): %s',
                        run.name, name, attempt.name, exc)
            return None
    return None


async def run_one(run, name):
    from arl.experiments.config import from_dict
    from arl.experiments.runner import run_native, validate_plan
    run=run.resolve();out=run/'async_eval'
    spec=json.loads((out/'spec.json').read_text())
    if spec.get('schema')!='arl.swe10.async_eval.v1':raise ValueError('unsupported async spec')
    if hashlib.sha256((run/'tasks.private.jsonl').read_bytes()).hexdigest()!=spec['tasks_sha256']:
        raise ValueError('frozen task records changed since training was prepared')
    eval_path=run/spec.get('evaluation_tasks_file','tasks.private.jsonl')
    if hashlib.sha256(eval_path.read_bytes()).hexdigest()!=spec.get('evaluation_tasks_sha256',spec['tasks_sha256']):
        raise ValueError('frozen evaluation task records changed since training was prepared')
    attempt=out/'results'/name/uuid.uuid4().hex
    config,batch=evaluation_config(run,name,spec,attempt)
    weights = config['models']['policy']['name']
    previous = saved_result(out/'metrics.jsonl', name, weights)
    if previous is not None:
        _publish_done(run, name, previous)
        return
    options=config['evaluate']['options']
    if options.get('router_replay'):
        from arl.models.vllm_overlay import prepare_overlay
        overlay=prepare_overlay()
        if overlay:
            sys.path.insert(0,str(overlay));os.environ['PYTHONPATH']=str(overlay)+os.pathsep+os.environ.get('PYTHONPATH','')
    plan=from_dict(config).plan('evaluate');validate_plan(plan)
    config_path = out/'configs'/f'{name}-{attempt.name}.json'
    with warn_on_write_error(config_path):
        config_path.parent.mkdir(exist_ok=True)
        write_json(config_path, config)
    attempt.mkdir(parents=True)
    start=time.monotonic()
    await run_native(plan,progress_path=out/'progress'/f'{name}.json')
    _check_and_finish(run, name, batch, attempt, spec, time.monotonic()-start, weights)


def main():
    code=0
    try:
        if len(sys.argv)>=4 and sys.argv[1]=='--finalize':
            run_path, ckpt = Path(sys.argv[2]), sys.argv[3]
            if len(sys.argv)==5:
                row = finalize_attempt(run_path, ckpt, Path(sys.argv[4]))
            elif len(sys.argv)==4:
                row = finalize_latest_attempt(run_path, ckpt)
                if row is None:
                    raise RuntimeError(f'no completed attempt found to finalize for {run_path.name}/{ckpt}')
            else:
                raise ValueError('usage: python -m arl.experiments.async_swe_eval --finalize RUN CKPT [ATTEMPT_DIR]')
            print(json.dumps(row, indent=2))
        elif len(sys.argv)==3:
            asyncio.run(run_one(Path(sys.argv[1]),sys.argv[2]))
        else:
            raise ValueError('usage: python -m arl.experiments.async_swe_eval RUN base|CHECKPOINT|final')
    except OSError as exc:
        if storage_error(exc):
            logger.warning("Evaluation storage unavailable, deferring %s: %s", sys.argv[-1], exc)
            code = os.EX_TEMPFAIL
        else:
            logger.exception("Evaluation failed")
            code = 1
    except BaseException:
        import traceback
        traceback.print_exc();code=1
    finally:
        for stream in (sys.stdout, sys.stderr):
            with warn_on_write_error(getattr(stream, "name", "evaluation log")):
                stream.flush()
        # ARM service cleans this process group before releasing the GPU lease.
        os._exit(code)


if __name__=='__main__':main()
