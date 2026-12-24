using Test, LinearMaps, Aqua

@testset "code quality" begin
    Aqua.test_all(LinearMaps, piracies = (broken=true,))
end
