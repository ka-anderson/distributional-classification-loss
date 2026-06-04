from typing import Dict, List

import pandas as pd

from evaluation.logfile_folder_to_df import exp_folders_to_df
from misc.helpers import exp_name, repo_dir


class LogfileFolderSummary():
    def __init__(self, 
                 exp_index, 
                 folder_name_pattern:List, 
                 target_value="testI_best_test_acc.",
                 filter:Dict[str, str|List[str]]={}, 
                 run_folder="output", 
                 group_folder=None,
                 min_seeds=3,
                 ) -> None:
        '''
        * folder_name_pattern and group_folder: see logfile_folder_to_df
        * a call to md() or csv() must refer to the columns defined in folder_name_pattern or group_folder
        '''
        
        df = exp_folders_to_df(exp_index=exp_index, folder_name_pattern=folder_name_pattern, filter=filter, run_folder=run_folder, target_value=target_value, group_folder=group_folder)

        mean_groups = folder_name_pattern.copy()
        if group_folder is not None:
            mean_groups.append(group_folder)
        if "seed" in mean_groups:
            mean_groups.remove("seed")

        if min_seeds > 1:
            has_min_entries = df.groupby(mean_groups)[target_value].transform("count").ge(min_seeds)
            df = df[has_min_entries] 

        df["mean_over_seeds"] = df.groupby(mean_groups)[target_value].transform("mean")

        self.target_value = target_value
        self.df = df
        self.exp_name = exp_name(exp_index)
    
    def _best_n_groups(self, group_by, n_per_group) -> pd.DataFrame:
        def top_n_with_ties(df_group):
            top_values = df_group["mean_over_seeds"].drop_duplicates().nlargest(n_per_group)
            return df_group[df_group["mean_over_seeds"].isin(top_values)]

        if group_by:
            return self.df.groupby(group_by).apply(top_n_with_ties)
        return top_n_with_ties(self.df)
    
    def md(self, group_by):        
        df = self._best_n_groups(group_by, n_per_group=1)
        df.to_markdown(repo_dir("experiments", self.exp_name, "summary.md"), index=False)

    def csv(self, group_by, mapping_fn, mapping_fn_parameters): 
        '''
        * mapping_fn_parameters: df columns that will be passed, in order, to the mapping function
        '''
        df = self._best_n_groups(group_by, n_per_group=1)
        for _, row in df.iterrows():
            print(mapping_fn(*[row[par] for par in mapping_fn_parameters]))




