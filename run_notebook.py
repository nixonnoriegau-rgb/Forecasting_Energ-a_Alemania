from pathlib import Path
import nbformat
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
n=nbformat.read(p/"Proyecto_Final.ipynb",as_version=4)
NotebookClient(n,timeout=600,kernel_name="python3",resources={"metadata":{"path":str(p)}}).execute()
nbformat.write(n,p/"Proyecto_Final.ipynb")
