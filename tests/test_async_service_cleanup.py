"""Exercise orphan cleanup with real process groups, without GPUs."""
import errno
import importlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, stdout='10.0.0.1\n')):
    service = importlib.import_module('arl.experiments.eval_service')


class CleanupTest(unittest.TestCase):
    def test_exited_leader_with_term_resistant_worker(self):
        with tempfile.TemporaryDirectory() as d:
            ready = Path(d) / 'ready'
            worker = 'import signal,time,pathlib; signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path(%r).touch(); time.sleep(60)' % str(ready)
            parent = ('import subprocess,sys,time,pathlib; subprocess.Popen([sys.executable,"-c",%r]); '
                      '\nwhile not pathlib.Path(%r).exists(): time.sleep(.01)') % (worker, str(ready))
            proc = subprocess.Popen([sys.executable, '-c', parent], start_new_session=True)
            try:
                proc.wait(timeout=5)
                self.assertTrue(service._group_alive(proc.pid))
                service._kill(proc, grace=.1)
                self.assertFalse(service._group_alive(proc.pid))
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()

    def test_reap_cleans_before_releasing_lease_for_success_and_failure(self):
        for rc in (0, 1):
            with self.subTest(rc=rc), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                (root / 'failed').mkdir()
                lock = root / 'running'
                lock.touch()
                run = SimpleNamespace(path=root, out=root, giveup_streak=0)
                job = SimpleNamespace(proc=Mock(), lease=Mock(), run=run, name='000005', t0=0, log_file=root / 'log')
                job.proc.poll.return_value = rc
                daemon = object.__new__(service.Daemon)
                daemon.jobs = [job]
                daemon.a = SimpleNamespace(retries=2)
                daemon.save_jobs = Mock()
                events = []
                job.lease.release.side_effect = lambda: events.append('release')
                with patch.object(service, '_kill', side_effect=lambda p: events.append('kill')), patch.object(service, 'lock_path', return_value=lock):
                    daemon.reap()
                self.assertEqual(events, ['kill', 'release'])
                self.assertEqual(daemon.jobs, [])
                self.assertFalse(lock.exists())

    def test_failed_cleanup_keeps_job_and_lease(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        job = SimpleNamespace(proc=Mock(), lease=Mock(), run=SimpleNamespace(out=root), name="base")
        job.proc.poll.return_value = 0
        daemon = object.__new__(service.Daemon)
        daemon.jobs = [job]
        with patch.object(service, '_kill', side_effect=RuntimeError('still alive')):
            with self.assertRaises(RuntimeError):
                daemon.reap()
        job.lease.release.assert_not_called()
        self.assertEqual(daemon.jobs, [job])

    def test_storage_defer_releases_job_without_consuming_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = SimpleNamespace(path=root, out=root, giveup_streak=1)
            (root / "running").mkdir()
            (root / "running/base").touch()
            job = SimpleNamespace(proc=Mock(), lease=Mock(), run=run, name="base", t0=0)
            job.proc.poll.return_value = os.EX_TEMPFAIL
            daemon = object.__new__(service.Daemon)
            daemon.jobs = [job]
            daemon.a = SimpleNamespace(retries=1, poll=5)
            daemon.save_jobs = Mock(side_effect=OSError(errno.ENOSPC, "full"))
            with patch.object(service, "_kill"):
                daemon.reap()
            job.lease.release.assert_called_once()
            self.assertFalse((root / "running/base").exists())
            self.assertFalse((root / "failed/base").exists())
            self.assertEqual(run.giveup_streak, 1)
            self.assertGreater(run.retry_after, service.time.monotonic())
            self.assertTrue(daemon.jobs_dirty)
            daemon.save_jobs.side_effect = None
            daemon._update_jobs_after_cleanup()
            self.assertFalse(daemon.jobs_dirty)

    def test_failed_claim_leaves_no_empty_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = SimpleNamespace(out=root)
            real_fdopen = os.fdopen
            def full_stream(fd, mode):
                os.close(fd)
                return real_fdopen(os.open("/dev/full", os.O_WRONLY), mode)
            with patch.object(os, "fdopen", side_effect=full_stream), self.assertRaises(OSError):
                service.try_lock(run, "base")
            self.assertFalse((root / "running/base").exists())
            self.assertTrue(service.try_lock(run, "base"))

    def test_republished_weights_require_a_new_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "checkpoints/000010/policy"
            new = root / "checkpoints/000010.2/policy"
            run = SimpleNamespace(out=root)
            (root / "done").mkdir()
            marker = root / "done/000010"
            with patch.object(service, "_checkpoints", return_value={"000010": {"sampler_path": str(new)}}):
                marker.write_text(json.dumps({"weights": str(old)}))
                self.assertNotIn("000010", service._done_set(run))
                marker.write_text(json.dumps({"weights": str(new)}))
                self.assertIn("000010", service._done_set(run))

    def test_log_full_does_not_prevent_launch_and_journal_full_cleans_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = SimpleNamespace(path=root, out=root, dp=1, pending_since={})
            lease = SimpleNamespace(cards=["0"], fds=[])
            daemon = object.__new__(service.Daemon)
            daemon.jobs = []
            daemon.a = SimpleNamespace(child_module="child", util=.8, ngpus=1)
            daemon.save_jobs = Mock(side_effect=OSError(errno.ENOSPC, "journal full"))
            with (
                patch.object(service, "child_env", return_value={}),
                patch.object(service.subprocess, "Popen") as spawn,
                patch.object(service, "_kill") as kill,
                patch("builtins.open", side_effect=OSError(errno.ENOSPC, "log full")),
                self.assertRaises(OSError),
            ):
                daemon.launch(run, "base", lease)
            self.assertEqual(spawn.call_args.kwargs["stdout"], subprocess.DEVNULL)
            kill.assert_called_once_with(spawn.return_value)
            self.assertEqual(daemon.jobs, [])

    def test_full_run_does_not_block_another_run_in_the_same_poll(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = []
            for name in ("full", "healthy"):
                path = Path(directory) / name
                path.mkdir()
                runs.append(SimpleNamespace(path=path, out=path, stopped="", retry_after=0,
                                            endpoint="", spec={"baseline": {"evaluate": {}}},
                                            unreachable=False, pending_since={}))
            full, healthy = runs
            daemon = service.Daemon(SimpleNamespace(gpus="0", ngpus=1, retries=2, poll=20))
            daemon.runs = {run.path: run for run in runs}
            first, second = Mock(cards=["0"]), Mock(cards=["0"])
            with (
                patch.object(daemon, "sync_queue"), patch.object(daemon, "write_status"),
                patch.object(service, "eval_reachable", return_value=True),
                patch.object(service, "next_ckpt", return_value="base"),
                patch.object(service, "probe", return_value=[]),
                patch.object(service, "try_lock", side_effect=[OSError(errno.ENOSPC, "disk full"), True]),
                patch.object(daemon, "pick", side_effect=[first, second]),
                patch.object(daemon, "launch") as launch,
            ):
                daemon.tick()
            first.release.assert_called_once()
            second.release.assert_not_called()
            self.assertGreater(full.retry_after, service.time.monotonic())
            launch.assert_called_once_with(healthy, "base", second)

    def test_refuses_own_group(self):
        with self.assertRaises(ValueError):
            service._kill_group(os.getpgrp())

    def test_orphan_record_without_process_still_removes_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lock = root / 'async_eval' / 'running' / 'base'
            lock.parent.mkdir(parents=True)
            lock.touch()
            (root / 'jobs.json').write_text(json.dumps([dict(scope=service.SCOPE, pgid=99999999, run=d, name='base')]))
            daemon = object.__new__(service.Daemon)
            daemon.save_jobs = Mock()
            with patch.object(service, 'STATE', root), patch.object(service, '_group_alive', return_value=False):
                daemon.reap_orphans()
            self.assertFalse(lock.exists())


if __name__ == '__main__':
    unittest.main()
