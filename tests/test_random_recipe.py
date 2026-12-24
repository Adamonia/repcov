import importlib.util
from pathlib import Path

from repcov.pairing import split_random
from repcov.run import family_of

spec = importlib.util.spec_from_file_location("random_recipe", Path(__file__).parents[1] / "scripts" / "random_recipe.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_split_random():
    assert split_random("random:FacebookAI/roberta-base") == ({}, "FacebookAI/roberta-base")
    assert split_random("FacebookAI/roberta-base") == ({}, "FacebookAI/roberta-base")
    rep = "random:lr=3e-5,ep=30,p=8:FacebookAI/roberta-base"
    assert split_random(rep) == ({"lr": 3e-5, "ep": 30, "p": 8}, "FacebookAI/roberta-base")
    assert family_of({"model": "finetune", "rep": rep}) == "random_init"


def test_choice_uses_dev_only_and_complete_recipes():
    def row(lr, ds, f1):
        return dict(status="ok", rep=f"random:lr={lr},ep=30,p=8:m", dataset=ds, dev_macro_f1=f1, macro_f1=0.0)
    rows = [row("1e-5", "a", .5), row("1e-5", "b", .6), row("3e-5", "a", .7), row("3e-5", "b", .6), row("1e-4", "a", .99)]
    assert mod.choose(rows)[0] == "random:lr=3e-5,ep=30,p=8:m"
