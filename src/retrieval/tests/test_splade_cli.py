from fakes import FakeSpladeEncoder
from helpers import make_store
from src.retrieval import splade_cli


def test_build_then_query_without_embedding_model(tmp_path, monkeypatch, capsys):
    make_store(tmp_path, monkeypatch)             # populate a real Chroma on disk
    from src.retrieval import config as cfg_mod
    monkeypatch.setattr(cfg_mod.settings, "SPLADE_INDEX_DIR", str(tmp_path / "idx"), raising=False)

    real_from_config = splade_cli.SpladeRetriever.from_config.__func__
    monkeypatch.setattr(
        splade_cli.SpladeRetriever, "from_config",
        classmethod(lambda cls, vs, config, encoder=None, build_on_init=True:
                    real_from_config(cls, vs, config, FakeSpladeEncoder(), build_on_init)),
    )
    monkeypatch.setattr(FakeSpladeEncoder, "describe_query",
                        lambda self, text, n=15: [("renal", 0.5)], raising=False)

    assert splade_cli.main(["build"]) == 0
    assert "'added': 5" in capsys.readouterr().out
    assert splade_cli.main(["build"]) == 0
    assert "'added': 0" in capsys.readouterr().out    # incremental: nothing to redo
    assert splade_cli.main(["query", "kidney"]) == 0
    assert "Renal failure" in capsys.readouterr().out
