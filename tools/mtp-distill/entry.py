#!/usr/bin/env python3
"""SageMaker entry wrapper: invokes sagemaker_entry.sh explicitly with bash."""
import os
import subprocess
import sys

def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "sagemaker_entry.sh")
    os.chmod(script, 0o755)
    res = subprocess.run(["/usr/bin/env", "bash", script], check=False)
    sys.exit(res.returncode)

if __name__ == "__main__":
    main()
