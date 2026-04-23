import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple


def region_fraction(theta):
	base = 0.84
	modulation = (
		0.08 * np.sin(3 * theta + 0.6)
		+ 0.05 * np.sin(5 * theta - 1.0)
		+ 0.03 * np.cos(7 * theta + 0.2)
	)
	return np.clip(base + modulation, 0.68, 0.95)


def radial_limit_to_rectangle(theta, cx, cy, x_min, x_max, y_min, y_max):
	cos_t = np.cos(theta)
	sin_t = np.sin(theta)

	x_num = np.where(cos_t > 0, x_max - cx, x_min - cx)
	y_num = np.where(sin_t > 0, y_max - cy, y_min - cy)

	x_limit = np.full_like(cos_t, np.inf, dtype=float)
	y_limit = np.full_like(sin_t, np.inf, dtype=float)

	mask_x = np.abs(cos_t) > 1e-10
	mask_y = np.abs(sin_t) > 1e-10

	np.divide(x_num, cos_t, out=x_limit, where=mask_x)
	np.divide(y_num, sin_t, out=y_limit, where=mask_y)

	return np.minimum(np.abs(x_limit), np.abs(y_limit))


def point_in_region(x, y, cx, cy, x_min, x_max, y_min, y_max):
	vx = x - cx
	vy = y - cy
	theta = np.arctan2(vy, vx)
	r = np.hypot(vx, vy)
	r_max = radial_limit_to_rectangle(theta, cx, cy, x_min, x_max, y_min, y_max)
	r_boundary = region_fraction(theta) * r_max
	return r <= r_boundary


def sample_uniform_in_region(rng, cx, cy, x_min, x_max, y_min, y_max):
	for _ in range(2000):
		x = rng.uniform(x_min, x_max)
		y = rng.uniform(y_min, y_max)
		if point_in_region(x, y, cx, cy, x_min, x_max, y_min, y_max):
			return np.array([x, y], dtype=float)
	return np.array([cx, cy], dtype=float)


def sample_hotspot_in_region(
	rng,
	hotspot,
	hotspot_std,
	cx,
	cy,
	x_min,
	x_max,
	y_min,
	y_max,
):
	for _ in range(2000):
		candidate = rng.normal(loc=hotspot, scale=hotspot_std, size=2)
		if point_in_region(candidate[0], candidate[1], cx, cy, x_min, x_max, y_min, y_max):
			return candidate
	return sample_uniform_in_region(rng, cx, cy, x_min, x_max, y_min, y_max)


def random_process_in_region(
	n_points=300,
	x_min=0.0,
	x_max=10.0,
	y_min=0.0,
	y_max=6.0,
	step_std=0.5,
	seed=42,
):
	rng = np.random.default_rng(seed)
	points = np.zeros((n_points, 2), dtype=float)
	cx = (x_min + x_max) / 2
	cy = (y_min + y_max) / 2
	points[0] = [cx, cy]

	center = np.array([cx, cy], dtype=float)
	hotspot = np.array([cx + 1.35, cy - 0.75], dtype=float)
	hotspot_std = np.array([0.32, 0.24], dtype=float)

	for i in range(1, n_points):
		if rng.random() < 0.20:
			points[i] = sample_hotspot_in_region(
				rng,
				hotspot,
				hotspot_std,
				cx,
				cy,
				x_min,
				x_max,
				y_min,
				y_max,
			)
			continue

		if rng.random() < 0.24:
			points[i] = sample_uniform_in_region(rng, cx, cy, x_min, x_max, y_min, y_max)
			continue

		noise = rng.normal(0.0, step_std, size=2)
		weak_drift = 0.015 * (center - points[i - 1])
		candidate = points[i - 1] + noise + weak_drift

		if point_in_region(candidate[0], candidate[1], cx, cy, x_min, x_max, y_min, y_max):
			points[i] = candidate
			continue

		for _ in range(10):
			noise = rng.normal(0.0, 0.7 * step_std, size=2)
			candidate = points[i - 1] + noise + weak_drift
			if point_in_region(candidate[0], candidate[1], cx, cy, x_min, x_max, y_min, y_max):
				points[i] = candidate
				break
		else:
			points[i] = sample_uniform_in_region(rng, cx, cy, x_min, x_max, y_min, y_max)

	return points


def build_region_polygon(cx, cy, x_min, x_max, y_min, y_max, n_boundary=720):
	theta = np.linspace(0, 2 * np.pi, n_boundary, endpoint=False)
	r_max = radial_limit_to_rectangle(theta, cx, cy, x_min, x_max, y_min, y_max)
	r = region_fraction(theta) * r_max
	x = cx + r * np.cos(theta)
	y = cy + r * np.sin(theta)
	return np.column_stack([x, y])


def ellipse_boundary_points(center, width, height, angle_deg, phi_values):
	a = width / 2.0
	b = height / 2.0
	angle = np.deg2rad(angle_deg)
	cos_a = np.cos(angle)
	sin_a = np.sin(angle)
	points = []
	for phi in phi_values:
		x0 = a * np.cos(phi)
		y0 = b * np.sin(phi)
		x = center[0] + x0 * cos_a - y0 * sin_a
		y = center[1] + x0 * sin_a + y0 * cos_a
		points.append((x, y))
	return np.asarray(points, dtype=float)


def tangent_points_to_ellipse(start, center, width, height, angle_deg):
	a = width / 2.0
	b = height / 2.0
	angle = np.deg2rad(angle_deg)
	cos_a = np.cos(angle)
	sin_a = np.sin(angle)

	dx = start[0] - center[0]
	dy = start[1] - center[1]

	x0 = cos_a * dx + sin_a * dy
	y0 = -sin_a * dx + cos_a * dy

	A = x0 / a
	B = y0 / b
	r = np.hypot(A, B)
	if r <= 1.0:
		raise ValueError("Start point must lie outside the ellipse to draw tangents.")

	phi = np.arctan2(B, A)
	delta = np.arccos(1.0 / r)
	thetas = [phi + delta, phi - delta]

	points = []
	for theta in thetas:
		x_local = a * np.cos(theta)
		y_local = b * np.sin(theta)
		x = center[0] + x_local * cos_a - y_local * sin_a
		y = center[1] + x_local * sin_a + y_local * cos_a
		points.append((x, y))
	return np.asarray(points, dtype=float)


def point_outside_ellipse(point, center, width, height, angle_deg, margin=1.02):
	a = width / 2.0
	b = height / 2.0
	angle = np.deg2rad(angle_deg)
	cos_a = np.cos(angle)
	sin_a = np.sin(angle)

	dx = point[0] - center[0]
	dy = point[1] - center[1]

	x0 = cos_a * dx + sin_a * dy
	y0 = -sin_a * dx + cos_a * dy

	r = np.hypot(x0 / a, y0 / b)
	return r >= margin


def draw_tangent_cone(ax, start, center, width, height, angle_deg, color, lw=1.6, alpha=0.8):
	tangent_pts = tangent_points_to_ellipse(start, center, width, height, angle_deg)
	for pt in tangent_pts:
		ax.plot([start[0], pt[0]], [start[1], pt[1]], color=color, lw=lw, alpha=alpha, zorder=5)
	return tangent_pts


def plot_prediction_step(
	ax,
	start,
	predicted_mean,
	outer_width,
	outer_height,
	inner_width,
	inner_height,
	violet_width,
	violet_height,
	violet_offset=(0.0, 0.0),
	transparency=0.28,
	angle=0.0,
):
	outer_alpha = transparency * 0.75
	inner_alpha = transparency * 1.05
	violet_alpha = min(0.95, transparency * 1.85)
	line_alpha = min(0.9, transparency * 2.5)

	draw_tangent_cone(
		ax,
		start=start,
		center=predicted_mean,
		width=outer_width,
		height=outer_height,
		angle_deg=angle,
		color="orange",
		lw=1.5,
		alpha=line_alpha,
	)
	draw_tangent_cone(
		ax,
		start=start,
		center=predicted_mean,
		width=inner_width,
		height=inner_height,
		angle_deg=angle,
		color="steelblue",
		lw=1.7,
		alpha=line_alpha,
	)

	outer_ellipse = Ellipse(
		xy=predicted_mean,
		width=outer_width,
		height=outer_height,
		angle=angle,
		facecolor="orange",
		edgecolor="orange",
		alpha=outer_alpha,
		lw=2,
		zorder=6,
	)
	inner_ellipse = Ellipse(
		xy=predicted_mean,
		width=inner_width,
		height=inner_height,
		angle=angle,
		facecolor="steelblue",
		edgecolor="steelblue",
		alpha=inner_alpha,
		lw=2,
		zorder=7,
	)
	violet_center = predicted_mean + np.asarray(violet_offset, dtype=float)
	violet_ellipse = Ellipse(
		xy=violet_center,
		width=violet_width,
		height=violet_height,
		angle=angle,
		facecolor="violet",
		edgecolor="purple",
		alpha=violet_alpha,
		lw=1.5,
		zorder=8,
	)

	for patch in (outer_ellipse, inner_ellipse, violet_ellipse):
		ax.add_patch(patch)

	ax.plot(start[0], start[1], marker="o", color="dimgray", markersize=3.0, zorder=9)
	return violet_center


def sample_violet_offset(rng, inner_width, inner_height, angle_deg, scale=0.28):
	angle = np.deg2rad(angle_deg)
	local_angle = rng.uniform(0.0, 2.0 * np.pi)
	radius = rng.uniform(0.0, scale)
	local = np.array([
		(radius * inner_width / 2.0) * np.cos(local_angle),
		(radius * inner_height / 2.0) * np.sin(local_angle),
	])
	rot = np.array([
		[np.cos(angle), -np.sin(angle)],
		[np.sin(angle), np.cos(angle)],
	])
	return rot @ local


def plot_randomized_rollout(ax, n_steps=10, seed=21):
	rng = np.random.default_rng(seed)
	start_x = rng.uniform(2.0, 8.0)
	start_y = rng.uniform(1.0, 4.0)
	start = np.array([start_x, start_y])
	angle_base = 5.0
	angle_offset = rng.uniform(-0.4, 0.4) * np.pi

	for step_idx in range(n_steps):
		outer_width = rng.uniform(1.0, 1.3)
		outer_height = rng.uniform(0.7, 0.9)
		inner_width = rng.uniform(0.6, 0.7)
		inner_height = rng.uniform(0.4, 0.5)
		violet_width = rng.uniform(0.25, 0.35)
		violet_height = rng.uniform(0.15, 0.25)

		for _ in range(100):
			step_angle = angle_offset + rng.uniform(0.5, 1.0) * np.pi
			step_length = rng.uniform(0.7, 1.1)
			predicted_mean = start + step_length * np.array([np.cos(step_angle), np.sin(step_angle)])
			if point_outside_ellipse(start, predicted_mean, outer_width, outer_height, angle_base + 1.5 * step_idx):
				break
		else:
			predicted_mean = start + np.array([1.35, 0.0])

		violet_offset = sample_violet_offset(rng, inner_width, inner_height, angle_base + 0.8 * step_idx, scale=0.58)
		start = plot_prediction_step(
			ax,
			start=start,
			predicted_mean=predicted_mean,
			outer_width=outer_width,
			outer_height=outer_height,
			inner_width=inner_width,
			inner_height=inner_height,
			violet_width=violet_width,
			violet_height=violet_height,
			violet_offset=violet_offset,
			transparency=max(0.06, 0.95 * (0.85 ** step_idx)),
			angle=angle_base + 0.7 * step_idx,
		)


def main():
	space = -1.0
	x_min, x_max = 0.0, 12.0
	y_min, y_max = 0.0, 8.0
	box_x_max = x_max + 2.0
	box_y_max = y_max + 2.0
	cx = (x_min + x_max) / 2
	cy = (y_min + y_max) / 2
	points = random_process_in_region(
		n_points=3000,
		x_min=x_min,
		x_max=x_max - space,
		y_min=y_min,
		y_max=y_max - space,
		step_std=0.5,
		seed=7,
	)
	for i in range(points.shape[0]):
		while not point_in_region(points[i, 0], points[i, 1], cx, cy, x_min, x_max - space, y_min, y_max - space):
			points[i] = sample_uniform_in_region(
				np.random.default_rng(7 + i),
				cx,
				cy,
				x_min,
				x_max - space,
				y_min,
				y_max - space,
			)
	region_polygon = build_region_polygon(cx, cy, x_min, x_max - space, y_min, y_max - space)

	fig, ax_left = plt.subplots(1, 1, figsize=(7, 5))
	rect = Rectangle(
		(x_min, y_min),
		box_x_max - x_min,
		box_y_max - y_min,
		fill=False,
		edgecolor="black",
		linewidth=2,
		label=r"$\mathcal{S}$",
	)
	ax_left.add_patch(rect)

	shaded_region = Polygon(
		region_polygon,
		closed=True,
		facecolor="green",
		edgecolor="none",
		alpha=0.23,
		label=r"$\mathcal{E}$",
		zorder=1,
	)
	ax_left.add_patch(shaded_region)

	ax_left.scatter(points[:, 0], points[:, 1], s=16, alpha=0.2, color="green", zorder=2)

	data_handle = Line2D(
		[0],
		[0],
		marker="o",
		color="none",
		markerfacecolor="green",
		markeredgecolor="green",
		markersize=4,
		label="data",
	)
	prediction_handle = (
		Line2D([0], [0], marker="o", linestyle="None", color="orange", markerfacecolor="orange", markeredgecolor="orange", markersize=10, alpha=0.45),
		Line2D([0], [0], marker="o", linestyle="None", color="steelblue", markerfacecolor="steelblue", markeredgecolor="steelblue", markersize=7, alpha=0.55),
		Line2D([0], [0], marker="o", linestyle="None", color="purple", markerfacecolor="violet", markeredgecolor="purple", markersize=5, alpha=0.75),
	)
	termination_handle = Line2D(
		[0],
		[0],
		marker="x",
		color="red",
		markersize=10,
		markeredgewidth=2.5,
		linestyle="None",
		label="termination",
	)

	for axis in (ax_left,):
		axis.set_xlim(x_min - 0.1, box_x_max + 0.1)
		axis.set_ylim(y_min - 0.1, box_y_max + 0.1)
		axis.set_aspect("equal")
		axis.set_xticks([])
		axis.set_yticks([])
		#axis.set_xlabel("x")
		#axis.grid(alpha=0.2)

	#ax_left.set_title("Random Process Points Inside a Rectangle")
	#ax_left.set_ylabel("y")

	plot_randomized_rollout(ax_left, n_steps=10, seed=17) #24
	plot_randomized_rollout(ax_left, n_steps=4, seed=24)
	ax_left.plot(1.60, 7.7, marker="x", color="red", markersize=15, markeredgewidth=3, zorder=20)
	ax_left.plot(0.63, 3.95, marker="x", color="red", markersize=15, markeredgewidth=3, zorder=20, label="termination")

	ax_left.legend(
		handles=[rect, shaded_region, data_handle, prediction_handle, termination_handle],
		labels=[r"$\mathcal{S}$", r"$\mathcal{E}$", "Data", "Prediction Step", "Termination"],
		loc="upper right",
		framealpha=0.95,
		handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
	)

	#ax_left.set_title("Random Process Points and Rollout")

	plt.tight_layout()
	plt.savefig("fig_one.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
	main()