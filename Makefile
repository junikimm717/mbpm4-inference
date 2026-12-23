# Reproducible local inference stack: llama.cpp (pinned) + Qwen4-35B-A3B Uncensored GGUF (pinned).
.PHONY: all deps build model serve translate bench pi clean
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

bench:
	./scripts/bench.sh

pi:
	./scripts/pi.sh $(PI_ARGS)

clean:
	rm -rf vendor/llama.cpp/build
