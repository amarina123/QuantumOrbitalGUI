import matplotlib.pyplot as plt
from cavity_pr_opt.config import DomainParams, QDSource
from cavity_pr_opt.visualization import plot_field

p = DomainParams(interface_kind="arc_coupler", projection="stereographic", grid_n=280)
s = QDSource(x=0.12, y=0.02)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
plot_field(p, s, use_kernel=False, ax=axes[0], title="Heuristic")
plot_field(p, s, use_kernel=True, ax=axes[1], title="Kernel")
plt.tight_layout()
plt.show()
