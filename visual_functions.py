import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.patches as mpatches

def geopandas_subplot1(figsize, df, column, title, cmap, legend_title, legend=True):
    fig, ax = plt.subplots(figsize=figsize)

    df.plot(
        column=column,
        cmap=cmap,
        legend=legend,
        ax=ax,
        edgecolor="grey",
        linewidth=0.4,
        legend_kwds={"label": legend_title, "shrink": 0.7}
    )
    ax.set_title(title)
    ax.axis("off")

    plt.tight_layout()
    plt.show()

    return fig



def geopandas_multi_subplot(ncols, df, columns, titles, cmap, legend_title,
                            percent_cols=None, vmin=None, vmax=None, figsize=None,
                            suptitle=None, legend=True):
    """
        Creates a grid of geopandas choropleth subplots, one per column.

        Parameters:
            gdf             : gpd.GeoDataFrame  — source data with geometry
            columns         : list[str]         — columns to plot, one per subplot
            titles          : list[str]         — subplot titles (must match len(columns))
            suptitle        : str | None        — optional figure-level title
            figsize         : tuple | None      — (width, height); auto-calculated if None
            ncols           : int               — number of columns in the grid (default 2)
            cmap            : str               — colormap applied to all subplots
            legend          : bool              — show legend/colorbar per subplot
            legend_title    : list[str]         — legend title
            percent_cols    : list[str] | None  — columns to clamp to vmin=0, vmax=100
            vmin_vmax       : dict | None       — per-column overrides: {"col": (vmin, vmax)}
                                                  takes precedence over percent_columns
            **plot_kwargs                       — passed to gdf.plot() for all subplots

        Returns:
            fig  : matplotlib.figure.Figure
            axes : np.ndarray of Axes (flattened)
        """
    # percent_columns = ['inc_lt_25K_PCT', 'inc_25K_50K_PCT', 'inc_50K_75K_PCT', 'inc_75K_100K_PCT',
    #                    'inc_100K_150K_PCT', 'inc_gt_150K_PCT']

    if len(columns) != len(titles):
        raise ValueError(f"Columns ({len(columns)}) and titles ({len(titles)}) must be the same length.")

    # Build a unified vmin/vmax lookup, with vmin_vmax taking precedence
    percent_columns = set(percent_cols or [])

    def get_bounds(col):
        if vmin is not None or vmax is not None:
            return vmin, vmax          # explicit override wins
        if col in percent_columns:
            return (0, .65)                # percentage shortcut
        return (None, None)                # let geopandas auto-scale

    n = len(columns)
    nrows = math.ceil(n / ncols)

    if figsize is None:
        figsize = (6 * ncols, 5 * nrows)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    axes = axes.flatten()  # always 1D for uniform indexing

    for i, (col, title) in enumerate(zip(columns, titles)):
        ax = axes[i]
        bounds = get_bounds(col)
        df.plot(
            column=col,
            ax=ax,
            cmap=cmap,
            legend=legend,
            edgecolor="grey",
            linewidth=0.4,
            legend_kwds={"label": legend_title[i], "shrink": 0.7},
            vmin=bounds[0],
            vmax=bounds[1]
        )
        ax.set_title(title)
        ax.axis("off")  # remove lat/lon tick marks — almost always cleaner for maps

    # hide any unused subplot slots
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=16, fontweight="bold", y=1.01)

    plt.tight_layout()

    return fig, axes


def create_barchart(df, columns, title, xlabel, ylabel):
    """
        Creates a bar chart from a DataFrame.

        Parameters:
            df       : pd.DataFrame — source data
            columns  : list[str]   — columns to plot (x=columns[0], y=columns[1])
            title    : str         — chart title
            xlabel   : str         — x-axis label
            ylabel   : str         — y-axis label

        Returns:
            fig : matplotlib.figure.Figure
        """
    fig, ax = plt.subplots(figsize=(12, 5))

    fig.patch.set_facecolor("#DEE2E6")
    ax.set_facecolor('#F2F2F2')

    x = df[columns[0]]
    y = df[columns[1]]

    plt.ticklabel_format(axis='y', style='plain')
    ax.set_xticks(range(len(x)))
    ax.set_xticklabels(x, rotation=90, ha="center")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.grid(alpha=0.3, linestyle='-.', color="#889696")

    plt.bar(x, y)
    plt.tight_layout()
    # plt.savefig("images/chicago_income_lt_25K_barchart.png", bbox_inches="tight")
    plt.show()

    return fig



def create_hbar(df, cols, x, labels, colors, title, xlabel):

    if len(cols) != len(labels):
        raise ValueError('Length of columns and labels do not match')
    elif len(cols) != len(colors):
        raise ValueError('Length of columns and colors do not match')

    n_bars = len(x)
    lefts = np.zeros(n_bars)

    fig_w = 15
    fig_h = n_bars * 0.65 + 1.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for col, label, color in zip(cols, labels, colors):
        values = df[col].values
        bars= ax.barh(
            x,
            values,
            left=lefts,
            color=color,
            label=label,
            height=0.5,
            edgecolor="grey",
            linewidth=0.4
        )
        for bar, val in zip(bars, values):
            if val >= 0.02:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.0%}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white",
                    fontweight="bold"
                )
        lefts += values

    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(axis="x", labelsize=9, colors="#555555")
    ax.tick_params(axis="y", labelsize=10, colors="#333333")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#dddddd")
    ax.xaxis.grid(True, color="#eeeeee", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    patches = [
        mpatches.Patch(color=c, label=l)
        for c, l in zip(colors, labels)
    ]
    fig.legend(
        handles=patches,
        # loc="best",
        bbox_to_anchor=(0.5, 0.0),      # figure-level coordinates (0–1)
        bbox_transform=fig.transFigure, # <-- anchors to figure, not axes
        ncol=3,
        frameon=False,
        fontsize=14,
        handlelength=2,
        handleheight=0.9,
    )

    ax.set_title(
        title,
        fontsize=14, fontweight="bold", color="#222222", pad=6
    )
    ax.set_xlabel(xlabel, fontsize=9, color="#555555", labelpad=4)

    plt.subplots_adjust(
        top    = 1 - 0.4  / fig_h,
        bottom =     0.5  / fig_h,
        left   =     2.5  / fig_w,
        right  = 1 - 0.3  / fig_w,
    )

    return fig