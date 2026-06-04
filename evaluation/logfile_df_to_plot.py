import logging

import pandas as pd
from evaluation.logfile_folder_to_df import exp_folders_to_df
from typing import Dict, List
import plotly.express as px
from plotly import graph_objects as go
from training.logger import ConsoleLogger
from plotly.colors import hex_to_rgb

def string_color_to_list(color_string):
    color_string = color_string.replace("rgb(", "").replace(")", "")
    color_values = color_string.split(",")
    color_values = [int(val) for val in color_values]
    return color_values

class LogfileFolderPlot:
    def __init__(self, 
                 exp_index, 
                 x_axis:str, 
                 folder_name_pattern, 
                 color:List[str]|str|None=None,  
                 y_axis="testI_best_test_acc.",
                 only_best_per_group=False,
                 filter:Dict[str, str|List[str]]={}, 
                 run_folder="output", 
                 group_folder=None):
        
        df = exp_folders_to_df(exp_index=exp_index, folder_name_pattern=folder_name_pattern, filter=filter, run_folder=run_folder, target_value=y_axis, group_folder=group_folder)

        self.x_axis = x_axis
        self.y_axis = y_axis
        self.plot_columns = [x_axis]
        # self.plot_col_raw_rgb = [hex_to_rgb(c) for c in px.colors.sequential.Viridis] # from plotly.colors import hex_to_rgb
        self.plot_col_raw_rgb = [hex_to_rgb(c) for c in px.colors.cyclical.mygbm][:-1]
        # self.plot_col_raw_rgb = [string_color_to_list(c) for c in px.colors.sequential.Rainbow]
        self.marker_symbols = ["circle", "x", "cross", "triangle-up", "diamond", "square"]

        if type(color) == list:
            combined_color_name = ",".join(color)
            df[combined_color_name] = df[color].apply(lambda row: ", ".join([f"{col}: {row[col]}" for col in color]), axis=1)
            self.color = combined_color_name
            self.plot_columns += [self.color]
        elif type(color) == str:
            self.color = color
            self.plot_columns += [self.color]
        else:
            self.color = None

        if only_best_per_group:
            # only the best values for everything that has no axis/color/symbol
            df = df.loc[df.groupby(self.plot_columns + ["seed"] if "seed" in df.columns else [])[y_axis].idxmax(),]  # type: ignore

        self.df = df

    def _figure_post_processing(self, fig:go.Figure):
        fig.update_layout({"height": 700})
        return fig

    def scatter(self, log_x, symbol=None):
        df = self.df.copy()
        # treat color/symbol as categorical values for the plot
        if self.color:
            df[self.color] = df[self.color].astype(str) 
        if symbol:
            df[symbol] = df[symbol].astype(str) 
        return self._figure_post_processing(px.scatter(df, x=self.x_axis, y=self.y_axis, color=self.color, log_x=log_x, symbol=symbol, opacity=.7))

    def box(self, sort_colors_by_mean=False, x_axis_categorical=False):
        '''
        * x_axis_string_mode: each x axis group is displayed next to the other as a categorical item, independent of its numerical value
        '''
        df = self.df 

        if not sort_colors_by_mean:
            df = df.sort_values(self.plot_columns)
            fig = px.box(df, x=self.x_axis, y=self.y_axis, color=self.color, boxmode="group", points="all")
        
        else:
            assert self.color is not None, "sort_colors_by_mean is True, but since color parameter is None, there are no groups to sort."

            df["group_rank"] = df.groupby(self.plot_columns)[self.y_axis].transform("mean")
            df["group_rank"] = df.groupby(self.x_axis)["group_rank"].rank(ascending=False)

            # if there are multiple colors assigned to the same rank: add different small decimal places to each color
            df["group_rank"] += df.groupby("group_rank")[self.color].rank() / 1000

            df = df.sort_values("group_rank")
            fig = px.box(df, x=self.x_axis, y=self.y_axis, color="group_rank", boxmode="group", points="all")

            rank_to_color = {}
            for x_axis_value in df[self.x_axis].unique():
                df_subset = df[df[self.x_axis] == x_axis_value]
                df_subset = df_subset[[self.color, "group_rank"]]
                # to_dict returns {"color":true_dict} (https://stackoverflow.com/a/34004356)
                df_subset = df_subset.set_index("group_rank").to_dict()[self.color]
                df_subset = {str(k): v for k, v in df_subset.items()}
                rank_to_color[x_axis_value] = df_subset 

            # set the customdata for each trace based on its attributes, because the plot seems to sort them differently than the df
            for trace in fig.data:
                trace_group_rank = trace.name # pyright: ignore[reportAttributeAccessIssue]
                trace_x_axis_values = trace.x # pyright: ignore[reportAttributeAccessIssue]
                trace.customdata = [rank_to_color[trace_x_axis_value][trace_group_rank] for trace_x_axis_value in trace_x_axis_values] # pyright: ignore[reportAttributeAccessIssue]

            fig.update_traces(hovertemplate="<b>%{customdata}</b><br>" + "%{y}")
            fig.update_layout(showlegend=False)

        fig.update_traces(boxmean=True)
        fig.update_layout(boxgroupgap=0, boxgap=.2)

        if x_axis_categorical:
            fig.update_xaxes(type='category') # https://plotly.com/python/categorical-axes/

        return self._figure_post_processing(fig)
    
    def _get_color_for_index(self, index, n_color_groups, saturated):
        opacity = 1 if saturated else .2
        if n_color_groups > 1:
            color_index = int((index / (n_color_groups-1)) * (len(self.plot_col_raw_rgb) - 1))
        else:
            color_index = 0
        return f"rgba({self.plot_col_raw_rgb[color_index][0]},{self.plot_col_raw_rgb[color_index][1]},{self.plot_col_raw_rgb[color_index][2]},{opacity})"

    def _get_color_list(self, length:int, saturated=True):
        return [self._get_color_for_index(i, length, saturated) for i in range(length)]

    def line(self, log_x=False):
        def _add_one_line(df_subset, fig:go.Figure, plot_col_index, name:str):
            fig.add_scatter(
                x=df_subset[self.x_axis], 
                y=df_subset["avg"], 
                mode="lines", 
                line_color=plot_col_saturated[plot_col_index],
                name=name,
                legendgroup=name,
            )
            fig.add_scatter(
                x=pd.concat([df_subset[self.x_axis], df_subset[self.x_axis][::-1]]),
                # y=pd.concat([df_subset["lower"], df_subset["upper"][::-1]]),
                y=pd.concat([df_subset["avg"] - df_subset["std"], df_subset["avg"][::-1] + df_subset["std"][::-1]]),
                mode="lines", 
                fill="toself",
                fillcolor=plot_col_transparent[plot_col_index],
                line={"width":0},
                hoverinfo="skip",
                showlegend=False,
                legendgroup=name,
            )
            fig.add_scatter(
                x=df_subset[self.x_axis], 
                y=df_subset[self.y_axis], 
                marker_symbol=self.marker_symbols[plot_col_index % len(self.marker_symbols)],
                mode="markers", 
                line_color=plot_col_transparent[plot_col_index],
                name=name,
                showlegend=False,
                legendgroup=name,
            )
            return fig

        df = self.df

        min_samples_per_group = df.groupby(self.plot_columns)[self.y_axis].count().min()
        avg_function = "median" if min_samples_per_group > 6 else "mean"
        if min_samples_per_group > 6:
            ConsoleLogger.log(f"At least {min_samples_per_group} in each group, using the median value.", level=logging.INFO)

        df["avg"] = df.groupby(self.plot_columns)[self.y_axis].transform(avg_function)
        # df["upper"] = df.groupby(self.plot_columns)[self.y_axis].apply(lambda x: mean_above_mean(x))
        # df["lower"] = df.groupby(self.plot_columns)[self.y_axis].transform(lambda x: np.percentile(x, q=.75))
        df["std"] = df.groupby(self.plot_columns)[self.y_axis].transform("std") / 2

        sort_values = ([self.color] if self.color else []) + [self.x_axis]
        df = df.sort_values(sort_values)
        fig = go.Figure()

        if self.color is not None:
            plot_col_saturated = self._get_color_list(len(df[self.color].unique()))
            plot_col_transparent = self._get_color_list(len(df[self.color].unique()), saturated=False)
            df = df.sort_values([self.x_axis])

            for i, color_value in enumerate(df[self.color].unique()):
                fig = _add_one_line(df[df[self.color] == color_value], fig, i, str(color_value))

        else:
            plot_col_saturated = self._get_color_list(1)
            plot_col_transparent = self._get_color_list(1, saturated=False)
            fig = _add_one_line(df, fig, 0, "")

        if log_x:
            fig.update_xaxes(type="log")

        return self._figure_post_processing(fig)

