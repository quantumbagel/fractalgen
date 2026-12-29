"""The dispatcher behind the threaded post, composite, equation and domain paths."""

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from unittest.mock import patch

import numpy as np

from fractalgen import parallel

TIMEOUT = 30


class ShareTests(unittest.TestCase):
    def setUp(self):
        # Use real threads on any machine, whatever its core count.
        self.pool = ThreadPoolExecutor(4)
        self.addCleanup(self.pool.shutdown)
        for name, value in (("WORKERS", 4), ("_pool", self.pool)):
            p = patch.object(parallel, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_every_job_runs_once(self):
        for n in (0, 1, 3, 500):
            for threads in (0, 1, 2, 4, 99):
                with self.subTest(n=n, threads=threads):
                    seen = []
                    parallel.share(seen.append, iter(range(n)), threads)
                    self.assertEqual(sorted(seen), list(range(n)))

    def test_helpers_stay_within_every_limit(self):
        for workers, threads, n, helpers in (
            (4, 4, 50, 3),
            (4, 2, 50, 1),
            (4, 99, 50, 3),
            (4, 4, 2, 1),
            (4, 4, 1, 0),
            (4, 4, 0, 0),
            (4, 1, 50, 0),
            (1, 4, 50, 0),
        ):
            with (
                self.subTest(workers=workers, threads=threads, n=n),
                patch.object(parallel, "WORKERS", workers),
                patch.object(self.pool, "submit", wraps=self.pool.submit) as submit,
            ):
                parallel.share(lambda _: None, range(n), threads)
                self.assertEqual(submit.call_count, helpers)

    def test_one_worker_never_creates_a_pool(self):
        used = set()
        with (
            patch.object(parallel, "WORKERS", 1),
            patch.object(parallel, "_executor", side_effect=AssertionError),
        ):
            parallel.share(lambda _: used.add(threading.get_ident()), range(20), 8)
        self.assertEqual(used, {threading.get_ident()})

    def test_caller_and_helpers_work_together(self):
        together = threading.Barrier(4)
        used = set()

        def job(_):
            together.wait(TIMEOUT)
            used.add(threading.get_ident())

        parallel.share(job, range(4), 4)
        self.assertEqual(len(used), 4)
        self.assertIn(threading.get_ident(), used)

    def test_helpers_get_the_callers_context(self):
        name = ContextVar("name", default="unset")
        together = threading.Barrier(4)
        seen = []

        def job(_):
            together.wait(TIMEOUT)
            seen.append((name.get(), np.geterr()["over"]))
            name.set("changed by a job")

        token = name.set("caller")
        self.addCleanup(name.reset, token)
        with np.errstate(over="raise"):
            parallel.share(job, range(4), 4)
        self.assertEqual(seen, [("caller", "raise")] * 4)

    def test_saturated_pool_leaves_the_work_to_the_caller(self):
        release = threading.Event()
        blockers = [self.pool.submit(release.wait, TIMEOUT) for _ in range(4)]
        used = []
        try:
            parallel.share(lambda _: used.append(threading.get_ident()), range(40), 4)
            self.assertFalse(any(b.done() for b in blockers))
        finally:
            release.set()
        self.assertEqual(used, [threading.get_ident()] * 40)
        # The dropped helpers must not run later either.
        self.pool.submit(int).result(TIMEOUT)
        self.assertEqual(len(used), 40)

    def test_calls_from_inside_the_pool_finish(self):
        def outer(_):
            seen = []
            parallel.share(seen.append, range(30), 4)
            return len(seen)

        jobs = [self.pool.submit(outer, i) for i in range(24)]
        self.assertEqual([j.result(TIMEOUT) for j in jobs], [30] * 24)

    def check_error(self, failing):
        """One job per thread; those in ``failing`` raise while the others still run."""
        caller = threading.get_ident()
        together = threading.Barrier(4)
        lock = threading.Lock()
        helpers, ran, finished = [], [], []

        def job(i):
            ran.append(i)
            with lock:
                role = "caller"
                if threading.get_ident() != caller:
                    role = len(helpers)
                    helpers.append(role)
            together.wait(TIMEOUT)
            if role in failing:
                raise ValueError(f"from {role}")
            time.sleep(0.1)
            finished.append(role)

        with self.assertRaisesRegex(ValueError, "from") as caught:
            parallel.share(job, range(200), 4)
        # Read at once: a job still running would be missing here.
        self.assertEqual(len(finished), 4 - len(failing))
        self.assertEqual(len(ran), 4, "jobs were started after the error")
        time.sleep(0.15)
        self.assertEqual((len(finished), len(ran)), (4 - len(failing), 4))
        return str(caught.exception)

    def test_an_error_joins_every_running_job_and_drops_the_rest(self):
        for failing in ({"caller"}, {0}, {2}, {0, 1}, {0, 1, 2}):
            with self.subTest(failing=failing):
                self.check_error(failing)

    def test_the_callers_own_error_wins(self):
        self.assertEqual(self.check_error({"caller", 0, 1}), "from caller")

    def test_failing_to_start_a_helper_joins_the_others(self):
        started, release = threading.Event(), threading.Event()
        finished = []
        submit = self.pool.submit

        def job(i):
            started.set()
            release.wait(TIMEOUT)
            time.sleep(0.05)
            finished.append(i)

        def flaky(*args):
            if started.is_set():
                release.set()
                raise RuntimeError("can't start new thread")
            future = submit(*args)
            started.wait(TIMEOUT)
            return future

        with (
            patch.object(self.pool, "submit", flaky),
            self.assertRaisesRegex(RuntimeError, "new thread"),
        ):
            parallel.share(job, range(50), 4)
        self.assertEqual(finished, [0])


if __name__ == "__main__":
    unittest.main()
