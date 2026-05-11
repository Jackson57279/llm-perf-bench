"""Tests for the workloads module."""

import pytest

from llm_perf_bench.workloads import Workload, WorkloadPreset, WorkloadSuite


class TestWorkload:
    """Tests for Workload dataclass."""

    def test_default_workload(self):
        """Test default workload values."""
        w = Workload()
        assert w.batch_size == 1
        assert w.prompt_length == 128
        assert w.gen_length == 128
        assert w.num_iterations == 10
        assert w.name is None

    def test_custom_workload(self):
        """Test custom workload values."""
        w = Workload(
            batch_size=4,
            prompt_length=1024,
            gen_length=512,
            num_iterations=50,
            name="test",
        )
        assert w.batch_size == 4
        assert w.prompt_length == 1024
        assert w.gen_length == 512
        assert w.num_iterations == 50
        assert w.name == "test"

    def test_validation_batch_size(self):
        """Test batch_size validation."""
        with pytest.raises(ValueError, match="batch_size"):
            Workload(batch_size=0)

    def test_validation_prompt_length(self):
        """Test prompt_length validation."""
        with pytest.raises(ValueError, match="prompt_length"):
            Workload(prompt_length=0)

    def test_validation_gen_length(self):
        """Test gen_length validation."""
        with pytest.raises(ValueError, match="gen_length"):
            Workload(gen_length=0)

    def test_validation_num_iterations(self):
        """Test num_iterations validation."""
        with pytest.raises(ValueError, match="num_iterations"):
            Workload(num_iterations=0)

    def test_total_tokens(self):
        """Test total token count."""
        w = Workload(prompt_length=128, gen_length=256)
        assert w.total_tokens() == 384

    def test_to_dict(self):
        """Test serialization."""
        w = Workload(batch_size=2, prompt_length=64, gen_length=128,
                     num_iterations=5, name="test")
        d = w.to_dict()
        assert d["batch_size"] == 2
        assert d["prompt_length"] == 64
        assert d["gen_length"] == 128
        assert d["num_iterations"] == 5
        assert d["name"] == "test"

    def test_from_dict(self):
        """Test deserialization."""
        w = Workload.from_dict({
            "batch_size": 4,
            "prompt_length": 512,
            "gen_length": 256,
            "num_iterations": 20,
            "name": "custom",
        })
        assert w.batch_size == 4
        assert w.prompt_length == 512
        assert w.gen_length == 256
        assert w.num_iterations == 20
        assert w.name == "custom"

    def test_from_dict_defaults(self):
        """Test that missing keys get default values."""
        w = Workload.from_dict({})
        assert w.batch_size == 1
        assert w.prompt_length == 128
        assert w.name is None

    def test_str_representation(self):
        """Test string representation."""
        w = Workload(name="test", batch_size=2)
        s = str(w)
        assert "test" in s
        assert "batch=2" in s


class TestWorkloadPreset:
    """Tests for workload presets."""

    def test_debug_preset(self):
        """Test DEBUG preset values."""
        w = WorkloadPreset.DEBUG.value
        assert w.name == "debug"
        assert w.batch_size == 1
        assert w.prompt_length == 16
        assert w.gen_length == 16
        assert w.num_iterations == 2

    def test_small_preset(self):
        """Test SMALL preset values."""
        w = WorkloadPreset.SMALL.value
        assert w.name == "small"
        assert w.batch_size == 1

    def test_medium_preset(self):
        """Test MEDIUM preset values."""
        w = WorkloadPreset.MEDIUM.value
        assert w.name == "medium"
        assert w.batch_size == 2

    def test_large_preset(self):
        """Test LARGE preset values."""
        w = WorkloadPreset.LARGE.value
        assert w.name == "large"
        assert w.batch_size == 4

    def test_xlarge_preset(self):
        """Test XLARGE preset values."""
        w = WorkloadPreset.XLARGE.value
        assert w.name == "xlarge"
        assert w.batch_size == 8

    def test_from_name_valid(self):
        """Test from_name with valid names."""
        w = WorkloadPreset.from_name("medium")
        assert w.name == "medium"
        assert w.batch_size == 2

    def test_from_name_case_insensitive(self):
        """Test case-insensitive name lookup."""
        w = WorkloadPreset.from_name("LARGE")
        assert w.name == "large"

    def test_from_name_invalid(self):
        """Test from_name with invalid name."""
        with pytest.raises(ValueError, match="workload preset"):
            WorkloadPreset.from_name("nonexistent")


class TestWorkloadSuite:
    """Tests for WorkloadSuite class."""

    def test_empty_suite(self):
        """Test empty suite creation."""
        suite = WorkloadSuite()
        assert len(suite) == 0
        assert suite.workloads == []

    def test_add_workload(self):
        """Test adding a single workload."""
        suite = WorkloadSuite()
        w = Workload(batch_size=2, name="test")
        suite.add(w)
        assert len(suite) == 1
        assert suite[0].batch_size == 2

    def test_add_preset(self):
        """Test adding a preset."""
        suite = WorkloadSuite()
        suite.add_preset(WorkloadPreset.SMALL)
        assert len(suite) == 1
        assert suite[0].name == "small"

    def test_initial_workloads(self):
        """Test initialization with workloads list."""
        workloads = [
            Workload(batch_size=1, name="a"),
            Workload(batch_size=2, name="b"),
        ]
        suite = WorkloadSuite(workloads)
        assert len(suite) == 2

    def test_from_presets(self):
        """Test creating suite from presets."""
        suite = WorkloadSuite.from_presets([
            WorkloadPreset.SMALL,
            WorkloadPreset.MEDIUM,
        ])
        assert len(suite) == 2
        assert suite[0].name == "small"
        assert suite[1].name == "medium"

    def test_scaling_sweep_batch(self):
        """Test scaling sweep over batch sizes."""
        suite = WorkloadSuite.scaling_sweep(
            batch_sizes=[1, 2, 4],
        )
        assert len(suite) == 3
        assert suite[0].batch_size == 1
        assert suite[1].batch_size == 2
        assert suite[2].batch_size == 4

    def test_scaling_sweep_multidim(self):
        """Test multidimensional scaling sweep."""
        suite = WorkloadSuite.scaling_sweep(
            batch_sizes=[1, 2],
            prompt_lengths=[64, 128],
        )
        assert len(suite) == 4  # 2 x 2 = 4 combinations

    def test_scaling_sweep_all_dims(self):
        """Test sweep over all three dimensions."""
        suite = WorkloadSuite.scaling_sweep(
            batch_sizes=[1, 2],
            prompt_lengths=[64, 128],
            gen_lengths=[64, 128],
        )
        assert len(suite) == 8  # 2 x 2 x 2

    def test_scaling_sweep_needs_dim(self):
        """Test that at least one dim must be provided."""
        with pytest.raises(ValueError, match="sweep dimension"):
            WorkloadSuite.scaling_sweep()

    def test_to_dict(self):
        """Test suite serialization."""
        suite = WorkloadSuite()
        suite.add(Workload(batch_size=1, name="a"))
        suite.add(Workload(batch_size=2, name="b"))
        data = suite.to_dict()
        assert len(data) == 2
        assert data[0]["batch_size"] == 1

    def test_iteration(self):
        """Test suite iteration."""
        suite = WorkloadSuite()
        suite.add_preset(WorkloadPreset.SMALL)
        suite.add_preset(WorkloadPreset.MEDIUM)
        names = [w.name for w in suite]
        assert names == ["small", "medium"]

    def test_str_empty(self):
        """Test string representation of empty suite."""
        suite = WorkloadSuite()
        assert "empty" in str(suite)

    def test_str_nonempty(self):
        """Test string representation of non-empty suite."""
        suite = WorkloadSuite()
        suite.add(Workload(batch_size=2, name="test"))
        s = str(suite)
        assert "test" in s
        assert "WorkloadSuite" in s
