#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def covariance_isoline_points(mean, variances, n_std=1.0, n_points=400):
	theta = np.linspace(0, 2 * np.pi, n_points)
	x = mean[0] + n_std * np.sqrt(variances[0]) * np.cos(theta)
	y = mean[1] + n_std * np.sqrt(variances[1]) * np.sin(theta)
	return x, y


def fuse_gaussians(distributions):
	means = np.array([dist["mean"] for dist in distributions])
	variances = np.array([dist["variances"] for dist in distributions])

	precisions = 1.0 / variances
	avg_precision = np.mean(precisions, axis=0)
	fused_variances = 1.0 / avg_precision

	avg_precision_weighted_mean = np.mean(precisions * means, axis=0)
	fused_mean = fused_variances * avg_precision_weighted_mean

	return fused_mean, fused_variances


def between_mean_variance(distributions, fused_mean):
	means = np.array([dist["mean"] for dist in distributions])
	return np.mean((means - fused_mean) ** 2, axis=0)


def kalman_update(mean, variance, y, measurement_variance):
	"""
	Compute Kalman update given measurement y.
	mean: μ_X (fused mean)
	variance: Σ_X (fused variance)
	y: measurement point
	measurement_variance: Σ_N (variance between means)
	"""
	# Kalman gain: K = Σ_X(Σ_X + Σ_N)^{-1}
	K = variance / (variance + measurement_variance)
	
	# Updated mean: μ_{X|Y=y} = μ_X + K(y - μ_X)
	updated_mean = mean + K * (y - mean)
	
	# Updated variance: Σ_{X|Y=y} = (I - K)Σ_X
	updated_variance = (1 - K) * variance
	
	return updated_mean, updated_variance


def main():
	distributions = [
		{"mean": np.array([1.0, 1.0]), "variances": np.array([0.1, 0.15]), "label": "Gaussian 1", "color": "tab:blue"},
		{"mean": np.array([1.3, 0.9]), "variances": np.array([0.15, 0.15]), "label": "Gaussian 2", "color": "tab:orange"},
		{"mean": np.array([0.8, 1.4]), "variances": np.array([0.1, 0.2]), "label": "Gaussian 3", "color": "tab:green"},
	]

	# Measurement point
	y = np.array([1.4, 0.8])

	fused_mean, fused_variances = fuse_gaussians(distributions)
	mean_spread_variance = between_mean_variance(distributions, fused_mean)
	augmented_fused_variances = fused_variances + mean_spread_variance
	fused_covariance = np.diag(fused_variances)
	augmented_fused_covariance = np.diag(augmented_fused_variances)
	
	# Compute Kalman update
	updated_mean, updated_variances = kalman_update(fused_mean, fused_variances, y, mean_spread_variance)

	print("Fused Gaussian parameters:")
	print(f"  mean = {fused_mean}")
	print(f"  covariance =\n{fused_covariance}")
	print(f"  between-mean variance = {mean_spread_variance}")
	print(f"  augmented covariance =\n{augmented_fused_covariance}")
	print(f"\nKalman Update:")
	print(f"  y = {y}")
	print(f"  updated mean = {updated_mean}")
	print(f"  updated variance = {updated_variances}")

	fig, axes = plt.subplots(1, 3, figsize=(24, 7))

	for ax_idx, ax in enumerate(axes):
		for i, dist in enumerate(distributions):
			x_iso, y_iso = covariance_isoline_points(dist["mean"], dist["variances"], n_std=1.0)
			label_text = r"Model predictions $\mathcal{N} (\mu^{e},\,\Sigma^{e})$" if i == 0 and ax_idx == 0 else None
			ax.plot(x_iso, y_iso, color="lightgray", linewidth=1.5, label=label_text)
			ax.scatter(
				dist["mean"][0],
				dist["mean"][1],
				marker="x",
				color="gray",
				s=60,
			)

		if ax_idx > 0:
			aug_fused_x_iso, aug_fused_y_iso = covariance_isoline_points(fused_mean, augmented_fused_variances, n_std=1.0)
			aug_label = "Model Uncertainty $\Sigma^{\Delta}$" if ax_idx == 1 else None
			ax.fill(
				aug_fused_x_iso,
				aug_fused_y_iso,
				color="orange",
				alpha=0.5,
				label=aug_label,
			)
			ax.plot(
				aug_fused_x_iso,
				aug_fused_y_iso,
				color="darkorange",
				linewidth=1.5,
			)
			
			fused_x_iso, fused_y_iso = covariance_isoline_points(fused_mean, fused_variances, n_std=1.0)
			fused_label = "ML Environment State $ \\mathcal{N} (\\bar{\\mu}, \\bar{\\Sigma})$" if ax_idx == 1 else None
			ax.fill(
				fused_x_iso,
				fused_y_iso,
				color="lightsteelblue",
				alpha=0.7,
				label=fused_label,
			)
			ax.plot(
				fused_x_iso,
				fused_y_iso,
				color="steelblue",
				linewidth=1.5,
			)
			mean_label = "Fused mean $\\bar{\mu}$" if ax_idx == 1 else None
			ax.scatter(
				fused_mean[0],
				fused_mean[1],
				marker="x",
				color="darkblue",
				s=90,
				#label=mean_label,
			)

		# Right plot: add Kalman update visualization
		if ax_idx == 2:
			# Add updated Gaussian in purple
			updated_x_iso, updated_y_iso = covariance_isoline_points(updated_mean, updated_variances, n_std=1.0)
			ax.fill(
				updated_x_iso,
				updated_y_iso,
				color="purple",
				alpha=0.5,
				label="Infoprop State $\\mathcal{N} (\\tilde{\mu}, \\tilde{\Sigma})$",
			)
			ax.plot(
				updated_x_iso,
				updated_y_iso,
				color="purple",
				linewidth=2,
			)
			ax.scatter(
				updated_mean[0],
				updated_mean[1],
				marker="x",
				color="purple",
				s=90,
			)
			
			# Add measurement point y as orange cross (plotted last to be in front)
			ax.scatter(
				y[0],
				y[1],
				marker="+",
				color="orange",
				s=200,
				linewidth=2,
				label="Measurement $\hat{s}$",
				zorder=10,
			)

		#ax.set_title("Fused Gaussian with Aleatoric and Epistemic Uncertainty")
		ax.set_aspect("equal", adjustable="box")
		ax.grid(alpha=0.25)
		ax.legend(fontsize=18)

	plt.tight_layout()
	fig.subplots_adjust(wspace=-0.2)
	output_path = Path(__file__).resolve().with_name("ip_plot.png")
	fig.savefig(output_path, dpi=200, bbox_inches="tight")
	print(f"Saved plot to: {output_path}")
	plt.show()


if __name__ == "__main__":
	main()
