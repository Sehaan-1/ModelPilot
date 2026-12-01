from modelpilot.core.config import get_config, reset_config_cache
from modelpilot.core.hocon import ConfigFactory, ConfigTree, HOCONConverter


def test_hocon_parse_and_triton_put_roundtrip():
    raw = 'platform=\\"tensorrt_plan\\" default_model_filename=\\"model.bin\\" dynamic_batching.preferred_batch_size=[1,2,4] max_batch_size=64'
    parsed = ConfigFactory.parse_string(raw).as_plain_ordered_dict()
    assert parsed["platform"] == '\\"tensorrt_plan\\"'
    assert parsed["default_model_filename"] == '\\"model.bin\\"'
    assert parsed["dynamic_batching"]["preferred_batching" if False else "preferred_batch_size"] == [1, 2, 4]
    assert parsed["max_batch_size"] == 64

    tree = ConfigTree()
    tree.put("input.0.name", "input_ids")
    tree.put("input.0.data_type", "TYPE_INT32")
    tree.put("input.0.dims", [-1, -1])
    tree.put("input.1.name", "attention_mask")
    tree.put("input.1.dims", [-1, -1])
    inputs = tree.get_list("input")
    assert len(inputs) == 2
    assert inputs[0]["name"] == "input_ids"
    assert inputs[1]["dims"] == [-1, -1]

    rendered = HOCONConverter.to_hocon(tree)
    assert "input_ids" in rendered
    assert "TYPE_INT32" in rendered

    pbtxt = """
    name: "my_model"
    platform: "onnxruntime_onnx"
    max_batch_size: 16
    input {
      name: "x"
      data_type: TYPE_FP32
      dims: [1, 4]
    }
    input {
      name: "y"
      data_type: TYPE_FP32
      dims: [1, 2]
    }
    """
    pb = ConfigFactory.parse_string(pbtxt)
    assert len(pb.get_list("input")) == 2
    assert pb["input"][1]["name"] == "y"


def test_hocon_comments_and_separators():
    raw = """
    # hash comment line
    // slash comment line
    a = 1           # trailing comment
    b : 2           // trailing comment
    c = 3
    """
    parsed = ConfigFactory.parse_string(raw).as_plain_ordered_dict()
    assert parsed == {"a": 1, "b": 2, "c": 3}


def test_hocon_scalar_coercion():
    parsed = ConfigFactory.parse_string(
        't=true\nf=FALSE\nn=null\ni=42\nneg=-7\npos=+3\nfl=0.5\ns=hello\nq="123"\nqq="true"'
    ).as_plain_ordered_dict()
    assert parsed["t"] is True
    assert parsed["f"] is False
    assert parsed["n"] is None
    assert parsed["i"] == 42
    assert parsed["neg"] == -7
    assert parsed["pos"] == 3
    assert parsed["fl"] == 0.5
    assert parsed["s"] == "hello"
    # quoted scalars stay strings
    assert parsed["q"] == "123"
    assert parsed["qq"] == "true"


def test_hocon_dotted_keys_nest():
    parsed = ConfigFactory.parse_string("a.b.c = 5").as_plain_ordered_dict()
    assert parsed == {"a": {"b": {"c": 5}}}


def test_hocon_repeated_blocks_special_keys_collect_into_list():
    parsed = ConfigFactory.parse_string(
        'input { name: "x" }\ninput { name: "y" }\noutput { name: "z" }'
    ).as_plain_ordered_dict()
    assert [i["name"] for i in parsed["input"]] == ["x", "y"]
    assert parsed["output"] == [{"name": "z"}]


def test_hocon_repeated_blocks_generic_keys_merge_flat():
    parsed = ConfigFactory.parse_string(
        "optimization { level = 1 }\noptimization { cache = true }"
    ).as_plain_ordered_dict()
    assert parsed["optimization"] == {"level": 1, "cache": True}


def test_hocon_lists_of_objects_and_scalars():
    parsed = ConfigFactory.parse_string(
        'vals = [1, 2.5, "three", true]\nobjs = [{a: 1}, {b: 2}]'
    ).as_plain_ordered_dict()
    assert parsed["vals"] == [1, 2.5, "three", True]
    assert parsed["objs"] == [{"a": 1}, {"b": 2}]


def test_hocon_escaped_quotes_in_strings():
    parsed = ConfigFactory.parse_string(r'name = "say \"hi\""').as_plain_ordered_dict()
    assert parsed["name"] == 'say "hi"'


def test_hocon_empty_structures():
    parsed = ConfigFactory.parse_string("obj {}\nlst = []").as_plain_ordered_dict()
    assert parsed["obj"] == {}
    assert parsed["lst"] == []


def test_hocon_to_hocon_roundtrip():
    raw = (
        'name: "m"\nmax_batch_size: 8\n'
        'input { name: "x"\n dims: [1, 4] }\n'
        'input { name: "y"\n dims: [2] }\n'
        "flags { enabled = true\n ratio = 0.25 }\n"
    )
    tree = ConfigFactory.parse_string(raw)
    rendered = HOCONConverter.to_hocon(tree)
    reparsed = ConfigFactory.parse_string(rendered).as_plain_ordered_dict()
    assert reparsed == tree.as_plain_ordered_dict()


def test_config_reads_modelpilot_conf_and_env(monkeypatch, tmp_path):
    conf_file = tmp_path / "modelpilot.conf"
    conf_file.write_text(
        """
        api {
          web_server: "http://web.local:8008"
          api_server: "http://api.local:8008"
          files_server: "http://files.local:8008"
          credentials {
            access_key: "acc123"
            secret_key: "sec456"
          }
        }
        """,
        encoding="utf-8",
    )
    monkeypatch.setenv("MODELPILOT_CONFIG_FILE", str(conf_file))
    reset_config_cache()
    cfg = get_config()
    assert cfg.is_remote is True
    assert cfg.api_host == "http://api.local:8008"
    assert cfg.web_host == "http://web.local:8008"
    assert cfg.files_host == "http://files.local:8008"
    assert cfg.access_key == "acc123"
    assert cfg.secret_key == "sec456"

    # Environment overrides conf file
    monkeypatch.setenv("MODELPILOT_API_HOST", "http://override:9000/")
    reset_config_cache()
    cfg2 = get_config()
    assert cfg2.api_host == "http://override:9000"
