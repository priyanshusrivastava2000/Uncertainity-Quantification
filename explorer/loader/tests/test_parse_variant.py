"""The directory-name parser (PLAN.md §3.2, §8.1).

One of the two places a silent bug hides: a misparsed name files a whole
variant's rows under the wrong method, split or seed, and nothing downstream
would notice.
"""

import pytest

from conftest import write_variant  # noqa: F401  (fixtures live there)


@pytest.mark.parametrize(
    "dir_name,method,split,seed",
    [
        ("13_fixed_split", "baseline", "50/50", 2026),
        ("13_fixed_split_corrected", "corrected", "50/50", 2026),
        ("13_fixed_split_calibrated", "calibrated", "50/50", 2026),
        ("13_fixed_split_60_40", "baseline", "60/40", 2026),
        ("13_fixed_split_70_30", "baseline", "70/30", 2026),
        ("13_fixed_split_corrected_seed2027", "corrected", "50/50", 2027),
        ("13_fixed_split_calibrated_seed2031", "calibrated", "50/50", 2031),
    ],
)
def test_parses_all_three_axes(loader, dir_name, method, split, seed):
    variant = loader.parse_variant(dir_name)
    assert (variant.method, variant.train_split, variant.seed) == (method, split, seed)
    assert variant.source_dir == dir_name


def test_slug_is_unique_per_axis_combination(loader):
    slugs = [
        loader.parse_variant(name).slug
        for name in (
            "13_fixed_split",
            "13_fixed_split_corrected",
            "13_fixed_split_calibrated",
            "13_fixed_split_60_40",
            "13_fixed_split_70_30",
            "13_fixed_split_corrected_seed2027",
        )
    ]
    assert len(set(slugs)) == len(slugs)
    assert loader.parse_variant("13_fixed_split").slug == "baseline-50-50-2026"


@pytest.mark.parametrize(
    "dir_name",
    [
        "13_fixed_split_bogus",
        "13_fixed_split_seed27",            # seed must be four digits
        "13_fixed_split_corrected_60_40x",
        "13_fixed_split_60_40_corrected",   # suffixes are ordered
        "14_robustness",
        "",
    ],
)
def test_unparseable_names_raise_rather_than_default(loader, dir_name):
    with pytest.raises(loader.LoaderError):
        loader.parse_variant(dir_name)


def test_discover_sorts_and_requires_the_four_core_files(loader, source_tree):
    variants = loader.discover_variants(source_tree)
    assert [v.source_dir for v in variants] == sorted(v.source_dir for v in variants)
    assert len(variants) == 3


def test_missing_source_directory_is_a_clear_error(loader, tmp_path):
    with pytest.raises(loader.LoaderError, match="does not exist"):
        loader.discover_variants(tmp_path / "nope")


def test_empty_source_directory_does_not_make_an_empty_database(loader, tmp_path):
    (tmp_path / "outputs").mkdir()
    with pytest.raises(loader.LoaderError, match="Refusing"):
        loader.discover_variants(tmp_path / "outputs")


def test_missing_required_file_is_named(loader, source_tree):
    (source_tree / "13_fixed_split_corrected" / "hierarchy_routing.csv").unlink()
    with pytest.raises(loader.LoaderError, match="hierarchy_routing.csv"):
        loader.discover_variants(source_tree)
