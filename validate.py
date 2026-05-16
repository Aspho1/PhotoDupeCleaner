

import os
from pathlib import Path
from typing import Any, List


class validateParam:
    '''
    Class of validators for the argparse input.
    '''
    @staticmethod
    def _directory(directory: Any) -> Path:
        if not isinstance(directory, str):
            raise ValueError(f'Invalid directory type. Must be type `str` (current: `{type(directory)}`)')
        # Check if the directory exists

        dir = Path(directory)
        if not (os.path.isdir(dir) or os.path.isfile(dir)):
            raise FileNotFoundError(f'Directory "{str(dir)}" does not exist')

        return dir

    @staticmethod
    def _output_directory(output_directory: Any) -> Path:
        if not isinstance(output_directory, str):
            raise Exception('Invalid value for "output_directory" parameter: must be of type `str`.')

        dir = Path(output_directory)
        if not (os.path.isdir(dir) or os.path.isfile(dir)):
            raise FileNotFoundError(f'Directory "{str(dir)}" does not exist')

        return dir

    @staticmethod
    def _exclude(exclude: Any) -> List[str]:
        if len(exclude) == 0:
            raise ValueError('Invalid exclude parameter: no exclude string provided.')

        if not isinstance(exclude, list):
            raise ValueError('Invalid exclude parameter: exclude should be type List[str].')

        if not all(isinstance(ex, str) for ex in exclude):
            raise ValueError('Invalid exclude parameter: exclude values must be of type STRING.')

        return exclude

    @staticmethod
    def _preserve_structure(preserve_structure: Any) -> bool:
        # Function that validates the 'exclude' preserve_structure
        if not isinstance(preserve_structure, bool):
            raise ValueError('Invalid preserve_structure parameter: Boolean value expected.')

        return preserve_structure

    @staticmethod
    def _processes(processes: Any) -> int:
        # Function that validates the 'processes' input parameter
        if not isinstance(processes, int):
            raise Exception('Invalid value for "processes" parameter: must be of type `int`.')

        if processes == 0:
            raise ValueError('Unable to use 0 processes. Try a value >0 and <os.cpu_count(). (use -1 for all maximum processes).')

        elif processes > (os.cpu_count() or 1):
            raise Exception('Invalid value for "processes" parameter: must be <= the number of CPU cores (os.cpu_count()).')

        elif (processes < -1):
            raise Exception('Invalid value for "processes" parameter: must specify a valid number of CPU cores ((1 <= x <= os.cpu_count()) | x == -1).')

        return processes

    @staticmethod
    def _method(method: Any) -> int:
        # Function that validates the 'method' input parameter
        if not isinstance(method, int):
            raise Exception('Invalid value for "method" parameter: must be of type `int`.')

        if method not in (0, 1, 2):
            raise ValueError('Invalid value for "method" parameter: integer must be in (0, 1, 2).')

        return method
    
    

    @staticmethod
    def _px_size(px_size: Any) -> int:
        # Function that validates the 'px_size' input parameter
        if not isinstance(px_size, int):
            raise Exception('Invalid value for "px_size" parameter: must be of type `int`.')

        if px_size <= 0:
            raise ValueError('Invalid value for "px_size" parameter: integer must be greater than zero (try a power of 2 (16, 32, 64, 128...)).')

        return px_size
    
