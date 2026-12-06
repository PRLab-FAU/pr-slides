function [] = lagrangeDual()

close all

figure(1)

x = [-1:0.01:5];

f0 = x.^2 + 1;

plot(x, f0, 'k-');

hold on
%plot(x, Lagrange(x, 0), 'b--');
plot(x, Lagrange(x, 1), 'b:');
plot(x, Lagrange(x, 2), 'b-');
plot(x, Lagrange(x, 3), 'b-.');
plot(x, 5, 'r-');
hold off

legend('f0', 'L(x,1)', 'L(x,2)', 'L(x,3)', 'g(\lambda)');

title('Objective and Lagrangian Dual');
xlabel('x');
ylabel('Function Values');

end

function L = Lagrange(x, l)
    
    L = x.^2 + 1 + l .* (x - 2) .* (x - 4);

end