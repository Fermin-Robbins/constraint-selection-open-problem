import pytest
from csop.assembly import (
    PlanLengthProxy,
    DAGDepthProxy,
    EditDistanceProxy,
    DependencyChainProxy,
    get_proxy,
    compute_assembly,
    PROXY_REGISTRY,
)


class TestPlanLengthProxy:
    def test_list_length(self):
        proxy = PlanLengthProxy()
        assert proxy.compute(["step1", "step2", "step3"]) == 3.0

    def test_empty_list(self):
        proxy = PlanLengthProxy()
        assert proxy.compute([]) == 0.0

    def test_tuple(self):
        proxy = PlanLengthProxy()
        assert proxy.compute((1, 2, 3, 4)) == 4.0

    def test_object_with_steps(self):
        class Plan:
            steps = ["a", "b"]

        proxy = PlanLengthProxy()
        assert proxy.compute(Plan()) == 2.0

    def test_non_iterable(self):
        proxy = PlanLengthProxy()
        assert proxy.compute(42) == 0.0


class TestDAGDepthProxy:
    def test_simple_chain(self):
        proxy = DAGDepthProxy()
        edges = [("a", "b"), ("b", "c"), ("c", "d")]
        assert proxy.compute(edges) == 4.0

    def test_diamond_dag(self):
        proxy = DAGDepthProxy()
        edges = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
        assert proxy.compute(edges) == 3.0

    def test_single_node(self):
        proxy = DAGDepthProxy()
        result = proxy.compute({"nodes": {"a"}, "edges": []})
        assert result == 1.0

    def test_empty_graph(self):
        proxy = DAGDepthProxy()
        assert proxy.compute([]) == 0.0

    def test_dict_format(self):
        proxy = DAGDepthProxy()
        graph = {"nodes": {"a", "b", "c"}, "edges": [("a", "b"), ("b", "c")]}
        assert proxy.compute(graph) == 3.0


class TestEditDistanceProxy:
    def test_identical_strings(self):
        proxy = EditDistanceProxy(reference="hello")
        assert proxy.compute("hello") == 0.0

    def test_single_edit(self):
        proxy = EditDistanceProxy(reference="hello")
        assert proxy.compute("hallo") == 1.0

    def test_empty_to_string(self):
        proxy = EditDistanceProxy(reference="")
        assert proxy.compute("abc") == 3.0

    def test_completely_different(self):
        proxy = EditDistanceProxy(reference="abc")
        assert proxy.compute("xyz") == 3.0

    def test_sequence_distance(self):
        proxy = EditDistanceProxy(reference=[1, 2, 3])
        assert proxy.compute([1, 2, 3]) == 0.0
        assert proxy.compute([1, 2, 4]) == 1.0

    def test_no_reference(self):
        proxy = EditDistanceProxy()
        assert proxy.compute("test") == 4.0  # distance from empty string


class TestDependencyChainProxy:
    def test_simple_chain(self):
        proxy = DependencyChainProxy()
        deps = {"a": ["b"], "b": ["c"], "c": []}
        assert proxy.compute(deps) == 3.0

    def test_diamond_deps(self):
        proxy = DependencyChainProxy()
        deps = {"d": ["b", "c"], "b": ["a"], "c": ["a"], "a": []}
        assert proxy.compute(deps) == 3.0

    def test_single_node(self):
        proxy = DependencyChainProxy()
        deps = {"a": []}
        assert proxy.compute(deps) == 1.0

    def test_empty_deps(self):
        proxy = DependencyChainProxy()
        assert proxy.compute({}) == 0.0

    def test_object_with_dependencies_attr(self):
        class Module:
            dependencies = {"x": ["y"], "y": []}

        proxy = DependencyChainProxy()
        assert proxy.compute(Module()) == 2.0


class TestRegistry:
    def test_all_proxies_registered(self):
        assert "plan_length" in PROXY_REGISTRY
        assert "dag_depth" in PROXY_REGISTRY
        assert "edit_distance" in PROXY_REGISTRY
        assert "dependency_chain" in PROXY_REGISTRY

    def test_get_proxy(self):
        proxy = get_proxy("plan_length")
        assert isinstance(proxy, PlanLengthProxy)

    def test_get_proxy_with_kwargs(self):
        proxy = get_proxy("edit_distance", reference="test")
        assert proxy.reference == "test"

    def test_get_unknown_proxy(self):
        with pytest.raises(ValueError):
            get_proxy("nonexistent")

    def test_compute_assembly_function(self):
        result = compute_assembly(["a", "b", "c"], proxy="plan_length")
        assert result == 3.0
