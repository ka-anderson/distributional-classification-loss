'''
Given a folder with experiment results, parse the log.json files created for each experiment into a dataframe. Each experiment folder will be translated to one dataframe row.
'''

import re
from typing import Dict, List
from misc.helpers import exp_name, repo_dir
from training.logger import ConsoleLogger
import pandas as pd
import json
import logging
import os
from os.path import join


def _raw_filter_key(filter_key:str):
    if filter_key.startswith("!"):
        return filter_key[1:]
    return filter_key


def value_dict_matches_filter(value_dict, filter:Dict[str, str|List[str]]):
    for filter_key, filter_value in filter.items():
        raw_filter_key = _raw_filter_key(filter_key)
        filter_value = filter_value if type(filter_value) == list else [filter_value]

        if (filter_key.startswith("!") and str(value_dict[raw_filter_key]) in filter_value) or \
        (not filter_key.startswith("!") and str(value_dict[raw_filter_key]) not in filter_value):
            return False
    return True


def get_number(string_input):
    try:
        number = re.findall(r"-?\d+(?:\.\d+)?", string_input)[0] # https://stackoverflow.com/questions/73580598/extracting-float-or-int-number-and-substring-from-a-string
    except:
        return string_input

    if "." in number:
        return float(number)
    return int(number)


def exp_folders_to_df(exp_index, folder_name_pattern, target_value, filter={}, run_folder="output", group_folder=None):
    '''
    Expected folder structure: run_folder/par_par_par or run_folder/group_folder/par_par_par
    * each par denotes a hyperparameter to be parsed into a corresponding column, numbers are extracted when present
    * all experiment folders are expected to adhere to the same naming pattern (folder_name_pattern)

    * filter: 
        * dict with {key: value} or {key: [values]}, to match only runs where the key has the given value(s). 
        * Single values are automatically parsed to str, lists have to be given as strings. 
        * if a filter key is prefixed with "!", the filter is inverted (given values are removed).

    * target_value: the value to read from the log.json
    '''
    for filter_key in filter.keys():
        raw_filter_key = _raw_filter_key(filter_key)
        if filter_key.startswith("!"):
            assert raw_filter_key not in filter.keys(), f"Filter key {raw_filter_key} is used both as filter and as anti-filter."
        assert raw_filter_key in folder_name_pattern + [group_folder], f"{raw_filter_key} is no folder name component and can not be used to filter."

    base_folder = repo_dir("experiments", exp_name(exp_index), run_folder)

    def folder_group_to_dict(group_folder_name):
        path = join(base_folder, group_folder_name) if group_folder_name else base_folder
        output = []

        for folder in os.listdir(path):
            run_properties = folder.split("_")
            if len(run_properties) != len(folder_name_pattern):
                ConsoleLogger.log(f"{join(path, folder)} does not match the pattern {folder_name_pattern} and will be ignored.", source="logfile_summary")
                continue

            out_dict = {property_name: get_number(property_value) for (property_name, property_value) in zip(folder_name_pattern, run_properties)} # type: ignore
            if group_folder_name:
                out_dict[group_folder] = get_number(group_folder_name)
            if not value_dict_matches_filter(out_dict, filter):
                continue

            try:
                with open(join(path, folder, "log.json"), 'r') as file:
                    file = json.load(file)
            except Exception as e:
                ConsoleLogger.log(f"Failed to load log file in {folder}.", level=logging.WARNING, source="logfile_summary")
                print(e)
                continue
            
            if target_value not in file.keys():
                ConsoleLogger.log(f"{folder} has no entries for target value {target_value} and will be ignored. Available keys: {file.keys()}", source="logfile_summary")
                continue
            out_dict[target_value] = float(file[target_value][-1]) # type: ignore


            output.append(out_dict)

        return output

    if group_folder:
        output = []
        for group_folder_name in os.listdir(base_folder):
            output.extend(folder_group_to_dict(group_folder_name))
    else:
        output = folder_group_to_dict(None)

    assert len(output) > 0, "No runs match the target pattern."
    return pd.DataFrame(output)