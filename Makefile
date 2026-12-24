# Local Qwen4-35B-A3B stack (M4 Pro, 24 GB).
.PHONY: all deps build model serve translate gui stop pi bench clean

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
	@echo "Stopped local llama-server and chat-agent (if running)."

pi:
	./scripts/pi.sh $(PI_ARGS)

bench:
	./scripts/bench.sh

clean:
	rm -rf vendor/llama.cpp/build
