# SQLite vs Redis as the shared store (mock server)

Measured on 2026-12-03 on an Apple Silicon Mac with `prlab scaling`, using step 2's measurements. Same campaign, 48-attempt budget, TPE sampler, mock server with 40 ms per request, 1 to 8 workers on one machine.

| Store | Workers | Attempts | Utilization | Attempts/hour | Pick time (s) |
|---|---|---|---|---|---|
| SQLite | 1 | 48 | 93.1% | 6,954 | 0.019 |
| SQLite | 2 | 49 | 84.2% | 12,921 | 0.019 |
| SQLite | 4 | 51 | 73.5% | 22,950 | 0.023 |
| SQLite | 8 | 55 | 56.1% | 34,935 | 0.041 |
| Redis | 1 | 48 | 95.4% | 7,168 | 0.014 |
| Redis | 2 | 49 | 89.8% | 13,639 | 0.013 |
| Redis | 4 | 51 | 78.7% | 24,406 | 0.011 |
| Redis | 8 | 55 | 65.8% | 40,986 | 0.009 |

What it shows:
- With SQLite, the time a worker spends between attempts (the optimizer reading the store and picking) doubles from 4 to 8 workers, because every worker locks one file. With Redis it stays flat.
- At 8 workers Redis gives about 17% more attempts per hour and about 10 points more utilization.
- Utilization falls with more workers in both cases mostly because these runs are short: starting the worker processes takes about a second, and that counts as idle time. Long runs will show higher numbers.

What it does not show:
- **The "Redis" here is fakeredis's TCP server**, a Python imitation that speaks the Redis protocol, because no Redis server is installed on this Mac. A real Redis server is faster, so the real gap is probably larger. Re-run on Byron's PC with `bash scripts/redis_tailscale.sh start` and `prlab scaling CONFIG --workers 1 2 4 8 --store sqlite=sqlite:///runs/{name}.db redis=redis://127.0.0.1:6380/0`.
- Nothing about a real model: there, each attempt takes seconds, so store overhead is a much smaller share and both stores will look closer. The store matters most with many workers and fast attempts, which is the Photon case (1,920 workers).
- Nothing about two machines over Tailscale (network latency adds to every store read).
