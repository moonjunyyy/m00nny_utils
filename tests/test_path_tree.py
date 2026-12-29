from m00nny_utils.system.path_tree import PathTree


def test_tree(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    (tmp_path / "x").write_text("12345")
    (tmp_path / "a" / "b" / "y").write_text("123")
    _tree = PathTree(str(tmp_path), depth_limit=10)
    assert sorted(_node.rel_path for _node in _tree) == ["/a/b/y", "/x"] and _tree.size == 8
    assert [_node.rel_path for _node in _tree.find("y")] == ["/a/b/y"]      # in a folder of a folder
