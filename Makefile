# Local Qwen4-35B-A3B stack (M4 Pro, 24 GB).
.PHONY: all deps build model serve translate gui stop pi bench telemetry telemetry-daemon telemetry-analyze clean

all: deps build model

deps:
	brew bundle --file=Brewfile

build:
	./scripts/build-llama.sh

model:
	./scripts/download-drafts.sh
	./scripts/download.sh

serve:
	./scripts/serve.sh

translate:
	PROFILE=translate ./scripts/serve.sh

gui:
	./scripts/gui.sh

stop:
	@pkill -f "vendor/llama.cpp/build/bin/llama-server" 2>/dev/null || true
	@pkill -f "chat-agent/server/index.mjs" 2>/dev/null || true
	@pkill -f "tools/telemetry.py --daemon" 2>/dev/null || true
	@echo "Stopped local llama-server, chat-agent, and telemetry daemon (if running)."

pi:
	./scripts/pi.sh $(PI_ARGS)

bench:
	./scripts/bench.sh

telemetry:
	python3 tools/telemetry.py --watch

telemetry-daemon:
	nohup python3 tools/telemetry.py --daemon >/dev/null 2>&1 </dev/null &
	@echo "Started tools/telemetry.py --daemon (log: tools/telemetry.jsonl)"

telemetry-analyze:
	python3 tools/telemetry.py --analyze $(or $(N),15)

clean:
	rm -rf vendor/llama.cpp/build
