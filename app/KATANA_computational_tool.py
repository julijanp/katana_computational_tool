#Author: Julijan Peric
#Project: KATANA - water activation model
#Version: 2.0 (December 2026)
#
# Entry point. The model lives in the 'katana' package next to this file.
#
#   python KATANA_computational_tool.py                  # uses config.txt
#   python KATANA_computational_tool.py config_pulse_sample.txt
#   python KATANA_computational_tool.py --help
##################################################################
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from katana.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
