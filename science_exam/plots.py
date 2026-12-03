import click
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


METHOD_LABELS = {"question_answer": "Вопрос и ответ", "answer_only": "Только ответ"}


def save_metric_plot(series, *, step, title, path, loss_label=None):
    metrics = [("map_at_3", "MAP@3"), ("accuracy_at_1", "Accuracy@1")]
    if loss_label is not None:
        metrics.insert(0, ("loss", loss_label))
    figure = Figure(figsize=(3.7 * len(metrics), 4), layout="constrained")
    axes = figure.subplots(1, len(metrics))
    figure.suptitle(title, fontweight="bold")
    for axis, (metric, label) in zip(axes, metrics):
        for name, rows in series.items():
            axis.plot(rows[step], rows[metric], marker="o", label=name)
        axis.set(title=label, xlabel={"epoch": "Эпоха", "fold": "Фолд"}[step])
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        axis.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(series), frameon=False)
    figure.savefig(path, dpi=160)
    click.echo(f"График сохранён в {path}")


def save_method_plot(frame, *, step, title, path, loss_label=None):
    series = {METHOD_LABELS[method]: rows.sort_values(step)
              for method, rows in frame.groupby("method", sort=False)}
    save_metric_plot(series, step=step, title=title, loss_label=loss_label, path=path)
