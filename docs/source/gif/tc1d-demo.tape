# VHS tape for the Tc1D command-line demo GIF (https://github.com/charmbracelet/vhs)
#
# Run from the repository root, with the environment where Tc1D is installed active:
#     vhs docs/source/gif/tc1d-demo.tape
#
# The GIF is rendered 1440 px wide (twice its display width) so it stays sharp on
# high-resolution screens when shown with :width: 720 in docs/source/index.rst.

Output docs/source/gif/tc1d-demo.gif

Set Shell "bash"
Set FontFamily "JetBrains Mono"
Set FontSize 26
Set Width 1440
Set Height 1000
Set Padding 40
Set Theme "OneHalfLight"
# Set Theme "Catppuccin Frappe"
Set TypingSpeed 15ms
Set Framerate 25

# Off-camera setup: indent the continuation line and start from a clear screen.
Hide
Type "export PS2='  ' && clear"
Enter
Sleep 500ms
Show

Sleep 500ms
Type `tc1d-cli --time 80.0 --ero-type 1 --ero-option1 12.0 --obs-age-file data/sample_data.csv --no-display-plots`
Sleep 1s
Enter

# Wait for the run to finish, then hold the final screen before the GIF loops.
Wait+Screen@60s /Execution completed/
Sleep 6s
