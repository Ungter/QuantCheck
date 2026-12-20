"""Path fields with keyboard entry and a native Textual file browser."""
from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DirectoryTree, Input, Static


class FileBrowser(ModalScreen):
    AUTO_FOCUS = '#location'
    BINDINGS = [('escape', 'dismiss', 'Cancel')]
    DEFAULT_CSS = '''
    FileBrowser { align: center middle; }
    FileBrowser > Vertical { width: 90%; max-width: 100; height: 90%; padding: 1 2;
                             background: $surface; border: round $primary; }
    FileBrowser Horizontal { height: 3; }
    FileBrowser Input { width: 1fr; }
    FileBrowser Button { min-width: 10; margin-left: 1; }
    FileBrowser DirectoryTree { height: 1fr; margin-top: 1; }
    '''

    def __init__(self, value, folders=False):
        super().__init__()
        self.folders = folders
        try:
            root = Path(value.strip()).expanduser().absolute()
            while not root.is_dir() and root != root.parent:
                root = root.parent
            self.folder = root if root.is_dir() else Path.cwd()
        except (ValueError, OSError, RuntimeError):
            self.folder = Path.cwd()

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static('Choose a file or enter a folder to browse')
            with Horizontal():
                yield Input(str(self.folder), id='location')
                yield Button('Up', id='up')
                yield Button('Cancel', id='cancel')
            yield DirectoryTree(self.folder)
            if self.folders:
                yield Button('Use this folder', id='use-folder', variant='primary')

    def on_directory_tree_file_selected(self, event):
        self.dismiss(str(event.path))

    def on_button_pressed(self, event):
        if event.button.id == 'use-folder':
            folder = Path(self.query_one(Input).value).expanduser()
            if folder.is_dir():
                self.dismiss(str(folder.absolute()))
            else:
                self.notify('Select a checkpoint folder first.', severity='warning')
        elif event.button.id == 'up':
            self._open(self.folder.parent)
        else:
            self.dismiss()

    def on_directory_tree_directory_selected(self, event):
        if self.folders:
            self.query_one(Input).value = str(event.path)

    def on_input_submitted(self, event):
        try:
            self._open(Path(event.value.strip()).expanduser().absolute())
        except (ValueError, OSError, RuntimeError) as exc:
            self.notify(str(exc), severity='error')

    def _open(self, path):
        if path.is_file():
            self.dismiss(str(path))
        elif path.is_dir():
            self.folder = path
            self.query_one(Input).value = str(path)
            tree = self.query_one(DirectoryTree)
            tree.path = path
            tree.focus()
        else:
            self.notify('Path not found', severity='warning')


class PathInput(Horizontal):
    DEFAULT_CSS = '''
    PathInput { height: 3; }
    PathInput > Input { width: 1fr; }
    PathInput > Button { margin-left: 1; min-width: 10; }
    '''

    def __init__(self, value='', placeholder='', *, folders=False, **kwargs):
        super().__init__(**kwargs)
        self.folders = folders
        self.field = Input(value, placeholder=placeholder)

    def compose(self) -> ComposeResult:
        yield self.field
        yield Button('Browse')

    @property
    def value(self):
        return self.field.value

    @value.setter
    def value(self, value):
        self.field.value = value

    def on_button_pressed(self, event):
        event.stop()
        self.app.push_screen(FileBrowser(self.value, self.folders), self._picked)

    def _picked(self, path):
        if path:
            self.value = path
            self.field.focus()
