=======================================================================================================================================================================================

### 

### &#x09;**A Simulation Modeling Baryogenesis Through Lepton Capture in the Chiral 			    Hypermagnetic Fields of Primordial Black Holes**



=======================================================================================================================================================================================



A general relativistic magnetohydrodynamics (GRMHD) simulation modeling the creation and amplification of hypermagnetic seed fields through the Biermann battery and MRI αΩ (alpha-Omega) dynamo, respectively, as well as photon decay γ ⟶ e⁺e⁻ and chiral asymmetry produced in the relativistic plasma around spinning primordial black holes.



###### **Clarification of terms:**



1. Colloquially in physics, lepton capture indicates electroweak leptogenesis, while in this case it indicates the literal capture of right handed electrons aligned to the chirality of the magnetic field.

2. For clarification on colloquial physics terms like baryon asymmetry/baryogenesis, leptogenesis, primordial black holes, chiral magnetic fields, and general context to this simulation subject, please refer to the following document:

\[will paste document link/website link here later - it has a bunch of links to both scientific papers and general science sites like CERN baryon asymmetry, as well as defined terms.]



\---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------



##### **IMPORTANT - before continuing, please note that this is not the file that controls the parameters for the simulation. This is simply an overview of the codebase, mainly the params.py file, where the parameters can be found.**



\---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------





=======================================================================================================================================================================================



###### ***Main Parameters - mass, spin, and radius***



=======================================================================================================================================================================================



These are the arrays of the primordial black hole mass, spin, and radius, the latter two of which are dimensionless. The num=# at the end of each dataset indicates the amount of divisions, or slices, the array is divided into. Higher number counts will lead to more testable masses and spin combinations, but will also increase the runtime. For the M1D array, the num value is the number of masses that the array will hold between the two values, in a logarithmic interval. For the a\_star array, the num value indicates the number of masses between the two values, in a linear interval.



**Masses of PBHs in grams - 1D array - logarithmic interval**

M1D = np.geomspace(1e4, 1e11, num=12)



**Dimensionless angular momentum of PBH - 1D array - linear interval**

a\_star = np.linspace(0.001, 0.999, num=5)



**Dimensionless radii of PBHs - 1D array - logarithmic interval**

x1D = np.geomspace(1 + 0.001, 10.0, num=500)





=======================================================================================================================================================================================



###### ***Secondary Parameters - iterations and resolution***



=======================================================================================================================================================================================



***ITERATIONS***

The iteration count describes the number of time steps the computer will simulate. It can be altered between 15000 and around 50000 before the time steps begin to become redundant, as the magnetic field growth will stagnate. At the lower end, however, be aware that the full evolution and maximum potential magnetic field strength might not be calculated. This is the main parameter, if mass and spin parameters cannot be changed, that is recommended to change in order to speed up the simulation. Lowering this number below 15000 is not recommended, because it will likely stunt the growth of the field and not provide accurate results.



***RESOLUTION***

The resolution is the parameter that defines the clarity and accuracy of the model. It highly influences the runtime of the model, so it is recommended to leave it at 20-30 for local simulations and only raise it to 50 or higher for supercomputers.



iterations = 25000 # maximum number of iterations to run the model for.



resolution = 25 # number of grid points in each dimension.





=======================================================================================================================================================================================

###### 

###### ***Global Constants***



=======================================================================================================================================================================================



These are constants used throughout the model. They are imported into the various functions used throughout the codebase. It is not recommended to change these values, as it can drastically affect the model accuracy.





*3D array combining M1D, x1D, and a\_star, the masses of the PBHs, the radii of the PBHs, and the angular momenta of the PBHs, respectively.*

M3D, x3D, a\_star\_3D = np.meshgrid(M1D, x1D, a\_star, indexing='ij') 



*The angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.*

a\_phys\_3D = a\_star\_3D \* M3D



*The polytropic index of the assumed pure hydrogen-ion plasma, which can be used to relate the enthalpy to the electron density and pressure gradients. Results in a polytropic equation of state factor Gamma to equal 4/3, indicating a high-energy relativistic plasma.*

n\_rel = 3.0



*The polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter.*

K = 1.0



*The mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.*

m\_p = 1.67262192e-24          



*the polytropic equation of state factor, which is used to relate the enthalpy to the electron density and pressure gradients in the assumed pure hydrogen-ion plasma.*

Gamma = 4/3                   



*Polar angle in radians (boyer-lindquist coordinates).*

theta = np.pi/2               



*Elementary charge in statcoulombs.*

e = 4.803e-10                 



*The gravitational constant.*

G = 6.674e-8                



*The speed of light.*

c = 2.9979e10                 



*The ion charge number. Since hydrogen-ion plasma is being used, this is 1.*

Z = 1.0  



*Boltzmann's constant*

k\_B = 1.3806e-16              



*Viscosity parameter of the standard disc.*

alpha\_visc = 0.2              



*Height of the disc.*

h\_in = 0.5                    



*The Schwinger limit, which is the maximum magnetic field strength that can be generated before quantum electrodynamics effects become significant.*

schwinger\_limit = 4.41e13     



*Reduced Planck's constant in erg\*s.*

h\_bar = 1.054571817e-27       



*Electron rest mass energy in erg.*

m\_e\_erg = 8.18710565e-7       



*Fine structure constant, which is a dimensionless physical constant characterizing the strength of the electromagnetic interaction between elementary*

*charged particles.*

alpha\_em = 1.0/137.036



*(U(1)) the anomaly coefficient, which is a dimensionless constant that characterizes the strength of the chiral anomaly in quantum field theory.*        

C\_anomaly = 1.0               (U(1)) the anomaly coefficient, which is a dimensionless constant that characterizes the strength of the chiral anomaly in quantum field theory.       



*Fermi coupling constant in erg\*cm^3.*

G\_F\_erg = 1.43585e-49         



*Riemann zeta function evaluated at 3, known as Apéry's constant, used for a normalization factor when integrating the planck distribution over all photons.*

zeta\_3 = 1.202056903159594285 



*Sphaleron conversion factor - to account for sphaleron transitions in the early universe. Can be replaced with a differential system for higher accuracy, however this is a fairly accurate approximation for the time being.*

C\_sph = 28/79                 



*The step correction for the time loops, to avoid exceeding python's integer limit. Technically, it is redundant, but it is there just in case to prevent errors.*

time\_step\_correction = 0.05   

