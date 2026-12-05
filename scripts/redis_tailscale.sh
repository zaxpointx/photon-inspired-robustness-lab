#!/usr/bin/env bash
# Shared results store for prlab: a Redis server on this machine (the one that hosts the run).
#
#   bash scripts/redis_tailscale.sh start         Redis on 127.0.0.1 only (one machine)
#   bash scripts/redis_tailscale.sh start --tailnet   also listen on this PC's Tailscale address,
#                                                 so other machines can join over Tailscale
#   bash scripts/redis_tailscale.sh stop | status | url
#
# Safety rules (also enforced by prlab, see src/prlab/safety.py check_store):
#   * it never listens on the LAN or the internet: only 127.0.0.1 and, with --tailnet,
#     this machine's Tailscale IPv4 address (100.64.0.0/10)
#   * it always has a password (made once, kept in runs/redis/password, never printed in reports)
#   * risky admin commands (CONFIG, FLUSHALL, FLUSHDB, DEBUG, SHUTDOWN) are switched off
#   * it uses port 6380 so it never collides with a system Redis on 6379
# Needs: redis-server (sudo apt install redis-server). Model servers are NOT shared; they stay on 127.0.0.1.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=runs/redis
PORT="${PRLAB_REDIS_PORT:-6380}"
mkdir -p "$DIR"
chmod 700 "$DIR"

password() {
  if [[ ! -s "$DIR/password" ]]; then
    (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$DIR/password")
  fi
  cat "$DIR/password"
}

cli() { redis-cli -p "$PORT" --no-auth-warning -a "$(password)" "$@"; }

case "${1:-}" in
  start)
    command -v redis-server >/dev/null || { echo "redis-server not found: sudo apt install redis-server" >&2; exit 1; }
    BIND="127.0.0.1"
    if [[ " $* " == *" --tailnet "* ]]; then
      command -v tailscale >/dev/null || { echo "tailscale not found. Install Tailscale first: https://tailscale.com/download/linux" >&2; exit 1; }
      TS_IP="$(tailscale ip -4 2>/dev/null | head -1)"
      if [[ ! "$TS_IP" =~ ^100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\. ]]; then
        echo "No Tailscale IPv4 address (got '${TS_IP}'). Run 'sudo tailscale up' first." >&2; exit 1
      fi
      BIND="127.0.0.1 $TS_IP"
    fi
    PW="$(password)"
    cat > "$DIR/redis.conf" <<EOF
bind $BIND
port $PORT
protected-mode yes
requirepass $PW
dir $(pwd)/$DIR
appendonly yes
daemonize yes
pidfile $(pwd)/$DIR/redis.pid
logfile $(pwd)/$DIR/redis.log
rename-command CONFIG ""
rename-command FLUSHALL ""
rename-command FLUSHDB ""
rename-command DEBUG ""
rename-command SHUTDOWN PRLAB_SHUTDOWN_$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')
EOF
    chmod 600 "$DIR/redis.conf"
    redis-server "$DIR/redis.conf"
    sleep 1
    cli ping >/dev/null && echo "Redis is up on: $BIND (port $PORT), password in $DIR/password"
    if [[ " $* " == *" --tailnet "* ]]; then
      echo "If ufw is on, allow it on the Tailscale interface only:  sudo ufw allow in on tailscale0 to any port $PORT proto tcp"
      echo "Send the password privately to whoever runs the other machine (never in a report). They use:"
      echo "  export PRLAB_REDIS_URL=redis://$(tailscale ip -4 | head -1):$PORT/0"
      echo "  export PRLAB_REDIS_PASSWORD=<the password>"
    fi
    echo "On this PC:  export PRLAB_REDIS_URL=redis://127.0.0.1:$PORT/0  PRLAB_REDIS_PASSWORD=\$(cat $DIR/password)"
    ;;
  stop)
    if [[ -s "$DIR/redis.pid" ]] && kill -0 "$(cat "$DIR/redis.pid")" 2>/dev/null; then
      kill "$(cat "$DIR/redis.pid")" && echo "Redis stopped (results saved in $DIR/appendonly*)"
    else
      echo "Redis is not running"
    fi
    ;;
  status)
    if cli ping 2>/dev/null | grep -q PONG; then echo "running on port $PORT"; else echo "not running"; fi
    ;;
  url)
    echo "redis://127.0.0.1:$PORT/0"
    ;;
  *)
    sed -n 2,17p "$0"; exit 1 ;;
esac
