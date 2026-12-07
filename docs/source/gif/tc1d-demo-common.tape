# Shared settings and steps for the Tc1D command-line demo GIFs
# (https://github.com/charmbracelet/vhs).
#
# Don't run this file directly. Run the light and dark tapes instead, from the
# repository root, with the environment where Tc1D is installed active:
#     vhs docs/source/gif/tc1d-demo-light.tape
#     vhs docs/source/gif/tc1d-demo-dark.tape
# Those two tapes set the output file and colour theme, then include this file.
#
# The GIFs are rendered 1440 px wide (twice their display width) so they stay sharp
# on high-resolution screens when shown with :width: 720 in docs/source/index.rst.

Set Shell "bash"
Set FontFamily "JetBrains Mono"
Set FontSize 26
Set Width 1440
Set Height 1000
Set Padding 40
Set TypingSpeed 15ms
Set Framerate 25

# Off-camera setup: make tc1d-cli always add --no-display-plots (so the visible
# command fits on one line) and start from a clear screen.
Hide
Type "alias tc1d-cli='tc1d-cli --no-display-plots' && clear"
Enter
Sleep 500ms
Show

Sleep 500ms
Type `tc1d-cli --time 80.0 --ero-option1 12.0 --obs-age-file data/sample_data.csv`
Sleep 1s
Enter

# Wait for the run to finish, then hold the final screen before the GIF loops.
Wait+Screen@60s /Execution completed/
Sleep 6s
