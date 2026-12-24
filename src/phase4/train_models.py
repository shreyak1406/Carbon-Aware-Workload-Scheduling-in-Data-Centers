"""Train the three Phase 2 models and save them in models/.   Run:  python train_models.py"""
from core import train_all

if __name__ == "__main__":
    info = train_all()
    print("Done. Models saved in the models/ folder.")
