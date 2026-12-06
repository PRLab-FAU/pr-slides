#
# Copyright © 2020 Stephan Seitz <stephan.seitz@fau.de>
#
# Distributed under terms of the GPLv3 license.

"""

"""
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import LatexFormatter
import os

inputDir = os.path.join(os.path.dirname(__file__), "input")
outputDir = os.path.join(os.path.dirname(__file__), "output")

if not os.path.exists(outputDir):
    os.makedirs(outputDir)

formatter = LatexFormatter(style='friendly', title="This is a title", linenos=False, escapeinside="xx",
                           titel="This is a title", verboptions="fontsize=\\footnotesize")


for i in os.listdir(inputDir):
    file = os.path.join(inputDir, i)
    if os.path.isfile(file):
        print(file)
        code = open(file).read()
        outputFile = open(os.path.join(outputDir, i + ".tex"), 'w+')
        print(highlight(code, PythonLexer(), formatter), file=outputFile)

defFile = open(os.path.join(outputDir, "pygmentsDefs.tex"), 'w+')
print(formatter.get_style_defs(), file=defFile)
