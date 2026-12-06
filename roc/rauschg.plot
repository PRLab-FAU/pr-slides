rm rauschg.ps
gnuplot <<eof
set terminal postscript color "Arial" 22
set output 'rauschg.ps'
set xlabel "% false alarm"
set ylabel "% detected" 
set style data lines
set xtics 5,10,100
set grid
set key at 80,30 
plot [0:100][0:105] 'ideal.data' title "ideal" lw 4, 'v1.data' title "V1" lw 4, 'v2.data'title "V2" lw 4, 'dumm.all' title "no knowledge" lw 4
eof
