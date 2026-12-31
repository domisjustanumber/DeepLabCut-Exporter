"""The conversation with the user. FreeMoCap starts this module."""

import traceback
from typing import Any, Literal

from freemocap_plugin_kit import Host, PluginError, connect
from freemocap_plugin_kit.converter import LICENSES, model_folder, model_id, point_names
from pydantic import BaseModel, ConfigDict, DirectoryPath, Field, create_model, field_validator

from deeplabcut_plugin.describe import PLUGIN, describe
from deeplabcut_plugin.project import MAX_SIDE, MIN_SIDE, Project, ProjectError, bodyparts, read_project

MAX_NAME = 40


class ChooseProject(BaseModel):
    """Choose the folder of a project that you trained with DeepLabCut 3: the folder that has config.yaml."""

    model_config = ConfigDict(title="Import a DeepLabCut project")
    folder: DirectoryPath = Field(title="Project folder")

    @field_validator("folder")
    @classmethod
    def _is_a_project(cls, folder: DirectoryPath) -> DirectoryPath:
        read_project(folder)
        return folder


def choices(project: Project) -> type[BaseModel]:
    """The last screen. It asks for the training run and the picture size only when the project does not tell them."""
    fields: dict[str, Any] = {}
    if project.run is None:
        fields["run"] = (Literal[tuple(project.runs)], Field(title="Training run"))
    if len(project.video_sizes) != 1:
        width, height = project.video_sizes[0] if project.video_sizes else (..., ...)
        text = "Of the full camera picture, in pixels. The project does not give one size."
        fields["width"] = (int, Field(width, title="Picture width", description=text, ge=MIN_SIDE, le=MAX_SIDE))
        fields["height"] = (int, Field(height, title="Picture height", description=text, ge=MIN_SIDE, le=MAX_SIDE))
    fields["license"] = (Literal[tuple(LICENSES)], Field(title="License of your model"))
    fields["name"] = (str, Field(project.task[:MAX_NAME], title="Name", min_length=1, max_length=MAX_NAME))
    return create_model("DescribeTheModel", __doc__="The model and its pipeline get this name in FreeMoCap.", **fields)


def import_project(host: Host) -> None:
    project = read_project(host.ask(ChooseProject).folder)
    choice = host.ask_name(choices(project))
    run = project.runs[project.run or choice.run]
    size = project.video_sizes[0] if len(project.video_sizes) == 1 else (choice.width, choice.height)
    model = model_id(choice.name)
    parts = bodyparts(run)
    try:
        points = dict(zip(parts, point_names(parts), strict=True))
    except ValueError as error:
        raise ProjectError(f"{error} Change the names of the points in DeepLabCut.") from error

    host.progress(None, "Starting DeepLabCut")
    from deeplabcut_plugin.convert import convert  # it loads DeepLabCut and PyTorch, which takes seconds

    converted = convert(project, run, size, points, model_folder(host.work_folder, PLUGIN, model), model, host.progress)
    differences = " and ".join(f"{share:.2%} in {precision}" for precision, share in converted.differences.items())
    host.notice(f"In a test on the processor, the converted model gives the results of DeepLabCut. The largest difference is {differences}.")
    if "fp16" not in converted.files:
        host.notice("The import has only the fp32 file, because this model does not work in fp16. It needs more memory, and can be slower.")
    if converted.picture is not None:
        file = host.work_folder / "check.png"
        file.write_bytes(converted.picture)
        host.show_picture(file, "The points that the converted model finds on a picture of your project")
    host.done(**describe(host.work_folder, converted, choice.name, choice.license))


def main() -> None:
    with connect() as host:
        try:
            import_project(host)
        except ProjectError as error:
            traceback.print_exc()  # the log has the cause, and the user gets the sentence
            raise PluginError(str(error)) from error


if __name__ == "__main__":
    main()
