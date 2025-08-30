# run_predict2.py （ルート）
from predict2.main import run
from predict2.config import Config

if __name__ == "__main__":
    cfg = Config()
    run(cfg)
