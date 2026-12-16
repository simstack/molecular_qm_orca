from molecular_qm_models.density_functional import Functional, FunctionalEnum
from molecular_qm_models.dispersion_correction import (
    DispersionCorrection as SharedDispersionCorrection,
    DispersionCorrectionEnum,
)
from molecular_qm_models.molecule import Atom, Molecule
from ..lib.orca_input import orca_input_factory
from ..lib.orca_main_lib import (
    add_grid_to_simple_input_line,
    set_method_and_basis_set_for_non_casscf_methods,
)
from ..models.orca_functional import OrcaFunctional
from ..models.orca_qm_input import OrcaDispersionCorrection, OrcaQMInput
from molecular_qm_models.qm_input import QMMethod


def _water() -> Molecule:
    molecule = Molecule()
    molecule.add_atom(Atom.from_coords("O", [0.0, 0.0, 0.117]))
    molecule.add_atom(Atom.from_coords("H", [0.0, 0.755, -0.471]))
    molecule.add_atom(Atom.from_coords("H", [0.0, -0.755, -0.471]))
    return molecule


def _qm_input(**overrides) -> OrcaQMInput:
    payload = {
        "molecule": _water(),
        "method": QMMethod.DFT,
        "functional": FunctionalEnum.B3LYP,
        "dispersion_correction": OrcaDispersionCorrection(value=DispersionCorrectionEnum.NONE),
    }
    payload.update(overrides)
    return OrcaQMInput(**payload)


def test_orca_functional_has_no_nested_dispersion():
    assert "dispersion_correction" not in OrcaFunctional.model_fields
    assert "dispersion_correction" in OrcaQMInput.model_fields
    assert "functional" in OrcaQMInput.model_fields


def test_orca_qm_input_schema_keeps_dispersion_as_sibling():
    schema = OrcaQMInput.json_schema()
    ui = OrcaQMInput.ui_schema()
    functional_schema = schema["properties"]["functional"]
    assert "dispersion_correction" in schema["properties"]
    assert "dispersion_correction" not in functional_schema.get("properties", {})
    assert "anyOf" not in schema["properties"]["dispersion_correction"]
    assert "basis_set" in schema["required"]
    assert "functional" in schema["required"]
    assert "dispersion_correction" in schema["required"]
    assert ui["ui:order"].index("functional") < ui["ui:order"].index("dispersion_correction")


def test_nested_functional_dispersion_is_lifted():
    nested = SharedDispersionCorrection(value=DispersionCorrectionEnum.D3BJ)
    model = _qm_input(
        functional=Functional(functional=FunctionalEnum.PBE, dispersion_correction=nested),
        dispersion_correction=None,
    )
    assert model.functional.keyword() == "PBE"
    assert "dispersion_correction" not in type(model.functional).model_fields
    assert model.dispersion_correction.value == DispersionCorrectionEnum.D3BJ


def test_dft_first_line_uses_sibling_dispersion():
    qm_input = _qm_input(
        functional=FunctionalEnum.B3LYP,
        dispersion_correction=OrcaDispersionCorrection(value=DispersionCorrectionEnum.D3BJ),
    )
    first_line = set_method_and_basis_set_for_non_casscf_methods(None, qm_input, "")
    assert "B3LYP" in first_line
    assert "D3BJ" in first_line
    assert "DFT-D3BJ" not in first_line


class _RecordingNodeRunner:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)

    def warning(self, message):
        self.messages.append(message)

    def log(self, message):
        self.messages.append(message)


def test_gfn2_xtb_first_line_uses_native_orca_keyword():
    qm_input = _qm_input(method=QMMethod.GFN2_XTB)
    runner = _RecordingNodeRunner()
    first_line = set_method_and_basis_set_for_non_casscf_methods(runner, qm_input, "def2/J")
    assert first_line == "Native-GFN2-xTB"
    assert not any("Defaulting to DFT" in message for message in runner.messages)


def test_gfn_xtb_first_line_uses_native_orca_keyword():
    qm_input = _qm_input(method=QMMethod.GFN_XTB)
    first_line = set_method_and_basis_set_for_non_casscf_methods(None, qm_input, "")
    assert first_line == "Native-GFN-xTB"


def test_native_xtb_first_line_keeps_prefix_and_skips_basis_and_dispersion():
    qm_input = _qm_input(
        method=QMMethod.GFN2_XTB,
        dispersion_correction=OrcaDispersionCorrection(value=DispersionCorrectionEnum.D3BJ),
    )
    first_line = set_method_and_basis_set_for_non_casscf_methods(
        None, qm_input, "def2/J", first_line="PrintLevel High"
    )
    assert first_line == "PrintLevel High Native-GFN2-xTB"


def test_grid_keyword_skipped_for_native_xtb():
    assert "DEFGRID" in add_grid_to_simple_input_line("B3LYP def2-SVP", _qm_input())
    xtb_input = _qm_input(method=QMMethod.GFN2_XTB)
    first_line = add_grid_to_simple_input_line("Native-GFN2-xTB", xtb_input)
    assert first_line == "Native-GFN2-xTB"


def test_xtb_orca_input_writer_first_line():
    qm_input = _qm_input(method=QMMethod.GFN2_XTB, optimization=True, solvent="chcl3")
    orca_input = orca_input_factory(qm_input, use_restart=False)
    tokens = orca_input.first_line.split()
    assert tokens[:2] == ["!", "Native-GFN2-xTB"]
    assert "Opt" in tokens
    assert "CPCM(CHCL3)" in tokens
    assert "DEFGRID2" not in tokens
    assert qm_input.functional.keyword() not in tokens
    assert qm_input.basis_set.basis_set.value not in tokens
