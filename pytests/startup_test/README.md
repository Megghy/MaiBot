# Graceful shutdown regression tests

Run the host lifecycle tests from the repository root with:

```sh
python -m pytest pytests/startup_test/test_graceful_shutdown.py -q -p no:cacheprovider
```

The tests exercise Worker signal handling, startup/shutdown handoff, cleanup ordering, and failure propagation with isolated service doubles. POSIX subprocess signal tests are skipped on Windows.
