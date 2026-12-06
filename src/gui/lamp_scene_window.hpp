#ifndef LUMICE_GUI_LAMP_SCENE_WINDOW_HPP
#define LUMICE_GUI_LAMP_SCENE_WINDOW_HPP

// Lamp (divergent light): a floating window with a 3D sketch of the lamp scene —
// the eye, the ground, the lamp with its beam cone, and the region of air that holds crystals —
// plus every lamp-scene number as a control.  Things in the sketch can be dragged: the lamp (in the
// vertical plane through the eye), the beam's direction and width, the top and bottom of the
// crystal layer, and the range.  It only writes state.sun.*; the re-run comes from the same
// state.sun diff as the Sun panel's sliders.

namespace lumice::gui {

struct GuiState;

// Whether the window is shown (toggled by the Sun panel's button; not part of the document).
bool& LampSceneWindowOpen();

// Call once per frame, with the other floating windows.
void RenderLampSceneWindow(GuiState& state);

// The numeric controls alone (beam + crystal layer), for reuse inside the window.
void RenderLampSceneControls(GuiState& state);

}  // namespace lumice::gui

#endif  // LUMICE_GUI_LAMP_SCENE_WINDOW_HPP
