"""Display helpers for the notebook: setup, tables and excerpts."""
import atexit
import numbers
import shutil
import warnings

import pandas as pd
from IPython.display import HTML, Image, display

from . import config, plots


def _format_value(value, digits):
    """Format one cell: thousands separators, fixed decimals, yes/no."""
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, numbers.Integral):
        return f'{value:,}'
    if isinstance(value, numbers.Real):
        if pd.isna(value):
            return ''
        return f'{value:,.{digits}f}'
    return '' if value is None else str(value)


def formatted(table, digits=2):
    """Return a copy of ``table`` with every cell formatted as text.

    Parameters
    ----------
    table : pandas.DataFrame
        Any table.
    digits : int
        Decimals for non-integer numbers.

    Returns
    -------
    pandas.DataFrame
        Same shape, all strings.
    """
    out = table.copy()
    for column in out.columns:
        out[column] = [
            _format_value(value.item() if hasattr(value, 'item')
                          else value, digits)
            for value in out[column]]
    return out


def show(table, digits=2):
    """Display a table without its index and with readable numbers.

    Parameters
    ----------
    table : pandas.DataFrame
        Table to show.
    digits : int
        Decimals for non-integer numbers.
    """
    display(HTML(formatted(table, digits).to_html(index=False)))


def show_screenshot(path, width=None):
    """Embed a saved screenshot in the notebook output.

    The image is stored in the output itself, so the HTML export
    shows it without the file next to it.

    Parameters
    ----------
    path : pathlib.Path
        PNG file to show.
    width : int, optional
        Display width in pixels; defaults to
        ``config.SCREENSHOT_WIDTH``.
    """
    if not path.is_file():
        print(f'Screenshot not found: {path}. Save it there and '
              'run this cell again.')
        return
    display(Image(filename=str(path),
                  width=width or config.SCREENSHOT_WIDTH))


def setup_notebook():
    """Apply the display settings the report uses, once, at the start.

    Silences ``FutureWarning`` notices about later library versions,
    which would otherwise be printed under the tables and do not affect
    any result; sets the shared figure style and the pandas display
    limits; and registers the removal of the staged Parquet, so the
    stage is cleared even if the run stops before the last cell.
    """
    warnings.filterwarnings('ignore', category=FutureWarning)
    plots.apply_style()
    pd.set_option('display.width', config.DISPLAY_WIDTH)
    pd.set_option('display.max_columns', config.DISPLAY_COLUMNS)
    atexit.register(shutil.rmtree, config.STAGE_DIR, True)


def first_rows(table, note, rows=None):
    """Return the first rows of a table, or a one-line note if empty.

    Parameters
    ----------
    table : pandas.DataFrame
        Table to show.
    note : str
        Text shown in place of an empty table.
    rows : int, optional
        Number of rows to keep; all rows when omitted.

    Returns
    -------
    pandas.DataFrame
        The leading rows, or a single ``result`` cell holding ``note``.
    """
    if not len(table):
        return pd.DataFrame({'result': [note]})
    return table if rows is None else table.head(rows)


def edges(table, rows):
    """Return the first and the last rows of a table.

    Parameters
    ----------
    table : pandas.DataFrame
        Table with one row per month, in month order.
    rows : int
        Number of rows kept from each end.

    Returns
    -------
    pandas.DataFrame
        ``rows`` leading rows followed by ``rows`` trailing rows.
    """
    return pd.concat([table.head(rows), table.tail(rows)])
