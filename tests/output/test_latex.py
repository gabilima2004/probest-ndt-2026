"""LaTeX table helpers."""

from ndt_analysis.output.latex import escape, to_plain_text


def test_escape_protects_table_cells():
    assert escape("Perda de pacotes (%)") == r"Perda de pacotes (\%)"


def test_plain_text_strips_latex_markup():
    assert to_plain_text(r"$\hat k = \num{1.301}$, $\hat\beta = \num{0.005614}$") == "k̂ = 1.301, β̂ = 0.005614"
    assert to_plain_text(r"$\mathrm{Gamma}(\num{1.419},\ \num{100.0})$") == "Gamma(1.419, 100.0)"
    assert to_plain_text(r"$q_{0{,}01}$") == "q_0.01"
    assert to_plain_text(r"Diferença (\%)") == "Diferença (%)"
