"""The conversation with the user. FreeMoCap starts this module."""

from typing import Annotated, Any, Literal

from freemocap_plugin import Host, PluginError, connect
from pydantic import BaseModel, ConfigDict, DirectoryPath, Field, create_model, field_validator

from deeplabcut_plugin.describe import MAX_NAME, PLUGIN, model_id_for, write_files
from deeplabcut_plugin.project import Project, ProjectError, read_project


Name = Annotated[str, Field(title="Name", min_length=1, max_length=MAX_NAME)]


class ChooseProject(BaseModel):
    """Choose the folder of a project that you trained with DeepLabCut 3: the folder that has config.yaml."""

    model_config = ConfigDict(title="Import a DeepLabCut project")
    folder: DirectoryPath = Field(title="Project folder")

    @field_validator("folder")
    @classmethod
    def _is_a_project(cls, folder: DirectoryPath) -> DirectoryPath:
        read_project(folder)
        return folder


class ChooseName(BaseModel):
    """The model and its pipeline get this name in FreeMoCap."""

    model_config = ConfigDict(title="Name the model")
    name: Name

    @field_validator("name")
    @classmethod
    def _gives_an_id(cls, name: str) -> str:
        model_id_for(name)
        return name


def choices(project: Project) -> type[ChooseName]:
    """The second screen. It asks for the training run and the picture size only when the project does not tell them."""
    fields: dict[str, Any] = {"name": (Name, project.task[:MAX_NAME])}
    if project.run is None:
        fields["run"] = (Literal[tuple(project.runs)], Field(title="Training run"))
    if len(project.video_sizes) != 1:
        width, height = project.video_sizes[0] if project.video_sizes else (..., ...)
        text = "Of the full camera picture, in pixels. The project does not give one size."
        fields["width"] = (int, Field(width, title="Picture width", description=text, ge=32, le=8192))
        fields["height"] = (int, Field(height, title="Picture height", description=text, ge=32, le=8192))
    return create_model("Choices", __base__=ChooseName, __doc__=ChooseName.__doc__, **fields)


def import_project(host: Host) -> None:
    folder = host.ask(ChooseProject).folder
    project = read_project(folder)
    choice = host.ask(choices(project))
    run = project.run or choice.run
    size = project.video_sizes[0] if len(project.video_sizes) == 1 else (choice.width, choice.height)
    name = choice.name
    while not host.claim_name(model_id_for(name)):  # before the long work
        host.notice("Give the model another name.")
        name = host.ask(ChooseName).name
    model_id = model_id_for(name)

    host.progress(None, "Starting DeepLabCut")
    from deeplabcut_plugin.convert import convert  # it loads DeepLabCut and PyTorch, which takes seconds

    model = convert(project, run, size, host.work_folder / PLUGIN / model_id, model_id, host.progress)
    differences = ", ".join(f"{share:.2%} in {precision}" for precision, share in model.differences.items())
    host.notice(f"The converted model gives the results of DeepLabCut. The largest difference is {differences}.")
    if model.picture is not None:
        file = host.work_folder / "check.png"
        file.write_bytes(model.picture)
        host.show_picture(file, "The points that the converted model finds on a picture of your project")
    host.done(**write_files(host.work_folder, model, name, model_id))


def main() -> None:
    with connect() as host:
        try:
            import_project(host)
        except ProjectError as error:
            raise PluginError(str(error)) from error


if __name__ == "__main__":
    main()
