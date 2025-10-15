#!/bin/bash
#convert a QT designer *.ui file to *.py
#pyuic5 $1 > $1.py

fName=$(basename $1)
fBname=${fName%.*}
pyuic5 $1 > $fBname.py
