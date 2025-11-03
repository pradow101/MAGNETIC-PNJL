include("parameters.jl")

xiu(M, B) = M^2 / (2*qu*B)
xid(M, B) = M^2 / (2*qd*B)

epsL(M) = sqrt(Λ^2 + M^2)

nimaxu(mu, M, B) = floor(Int, (mu^2 - M^2)/(2*qu*B))
nimaxd(mu, M, B) = floor(Int, (mu^2 - M^2)/(2*qd*B))

function Omegavac(M)
    a = M^4 * log((Λ + epsL(M))/M) - epsL(M)*Λ*(Λ^2 + epsL(M)^2)
    return Nc*a/(4π^2)
end

function Omegamagu(M,B)
    a = zeta(-1, xiu(M,B)) - 0.5*(xiu(M,B)^2 - xiu(M,B))*log(xiu(M,B)) + 0.25*xiu(M,B)^2
    return -Nc*(qu*B)^2*a/(2π^2)
end

function Omegamagd(M,B)
    a = zeta(-1, xid(M,B)) - 0.5*(xid(M,B)^2 - xid(M,B))*log(xid(M,B)) + 0.25*xid(M,B)^2
    return -Nc*(qd*B)^2*a/(2π^2)
end

function Omegamedu(M, B, mu)
    a = -Nc*qu*B*(mu*sqrt(max(0.0, mu^2 - M^2)) - M^2*log((mu + sqrt(max(0.0, mu^2 - M^2)))/M))/(4π^2)
    b = -Nc*qu*B*sum(n -> (
        mu*sqrt(max(0.0, mu^2 - (M^2 + 2*n*qu*B))) -
        (M^2 + 2*n*qu*B)*log((mu + sqrt(max(0.0, mu^2 - (M^2 + 2*n*qu*B))))/sqrt(M^2 + 2*n*qu*B)))
        ,1:nimaxu(mu, M, B))/(2π^2)
    return a + b
end

function Omegamedd(M, B, mu)
    a = -Nc*qd*B*(mu*sqrt(max(0.0, mu^2 - M^2)) - M^2*log((mu + sqrt(max(0.0, mu^2 - M^2)))/M))/(4π^2)
    b = -Nc*qd*B*sum(n -> (
        mu*sqrt(max(0.0, mu^2 - (M^2 + 2*n*qd*B))) -
        (M^2 + 2*n*qd*B)*log((mu + sqrt(max(0.0, mu^2 - (M^2 + 2*n*qd*B))))/sqrt(M^2 + 2*n*qd*B)))
        ,1:nimaxd(mu, M, B))/(2π^2)
    return a + b
end

function condvac(M)
    a = Λ*sqrt(Λ^2 + M^2) - M^2*log((Λ + sqrt(Λ^2 + M^2))/M)
    return -M*Nc*a/(2π^2)
end

function condmagu(M,B)
    a = log(gamma(xiu(M,B))) - 0.5*log(2π) + xiu(M,B) - 0.5*(2*xiu(M,B) - 1)*log(xiu(M,B))
    return -M*Nc*qu*B*a/(2π^2)
end

function condmagd(M,B)
    a = log(gamma(xid(M,B))) - 0.5*log(2π) + xid(M,B) - 0.5*(2*xid(M,B) - 1)*log(xid(M,B))
    return -M*Nc*qd*B*a/(2π^2)
end

function condmedu(M, B, mu)
    a = (M*qu*B*Nc)*log((mu + sqrt(max(0.0, mu^2 - M^2)))/M)/(2π^2)
    b = (M*qu*B*Nc)*sum(n -> (
        log((mu + sqrt(max(0.0, mu^2 - (M^2 + 2*n*qu*B))))/sqrt(M^2 + 2*n*qu*B)))
        ,1:nimaxu(mu, M, B))/(π^2)
    return a + b
end

function condmedd(M, B, mu)
    a = (M*qd*B*Nc)*log((mu + sqrt(max(0.0, mu^2 - M^2)))/M)/(2π^2)
    b = (M*qd*B*Nc)*sum(n -> (
        log((mu + sqrt(max(0.0, mu^2 - (M^2 + 2*n*qd*B))))/sqrt(M^2 + 2*n*qd*B)))
        ,1:nimaxd(mu, M, B))/(π^2)
    return a + b
end

function condensate(M, B, mu)
    return condvac(M) + condmagu(M, B) + condmagd(M, B) + condmedu(M, B, mu) + condmedd(M, B, mu)
end

function densu(mu, M, B)
    a = 3*qu*B*sqrt(max(0.0, mu^2 - M^2))/(2π^2)
    b = 3*qu*B*sum(n -> sqrt(max(0.0, mu^2 - (M^2 + 2*n*qu*B))),1:nimaxu(mu, M, B))/(π^2)
    return a + b
end

function densd(mu, M, B)
    a = 3*qd*B*sqrt(max(0.0, mu^2 - M^2))/(2π^2)
    b = 3*qd*B*sum(n -> sqrt(max(0.0, mu^2 - (M^2 + 2*n*qd*B))),1:nimaxd(mu, M, B))/(π^2)
    return a + b
end

function density(mu, M, B)
    return densu(mu, M, B) + densd(mu, M, B)
end

function plkvpt(phi, mu)
    a1*mu^4*phi^2 + a3*T0^4*log(1 - 6*phi^2 + 8*phi^3 - 3*phi^4)
end

function potential(M, B, mu, phi)
    return Omegavac(M) + Omegamagu(M, B) + Omegamagd(M, B) + Omegamedu(M, B, mu) + Omegamedd(M, B, mu) + Gs*condensate(M, B, mu) - Gv*density(mu, M, B)^2 + plkvpt(phi, mu)
end

function gapM(M, B, mu, phi)
    ForwardDiff.derivative(Mi -> potential(Mi, B, mu, phi), M)
end

function gapphi(M, B, mu, phi)
    ForwardDiff.derivative(phii -> potential(M, B, mu, phii), phi)
end

function gapmu(M, B, mu, phi)
    ForwardDiff.derivative(mui -> potential(M, B, mui, phi), mu)
end
