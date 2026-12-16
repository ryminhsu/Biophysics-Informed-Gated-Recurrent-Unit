"""Modvege (Jouven et al., 2006): daily simulation of the green and dead, vegetative and reproductive
compartments. modvege() runs one year; `reset` replaces the green vegetative biomass on given days.

Adapted from the Python implementation of Modvege by the JRC Agri4Cast team
(https://code.europa.eu/agri4cast/modvege), licensed under the EUPL v1.2 (see LICENSE in this folder)."""
import math
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

columns = ['DOY', 'TEMPERATURE', 'PARi', 'PP', 'PET',
           'eta', 'lai', 'gcut_height', 'grazing_animal_count', 'grazing_avg_animal_weight']

def getAverageHeight(biomass, bulkDensity):
    """
    Return the height

    :param biomass: biomass
    :param bulkDensity: bulk density
    :return: the average height
    """
    return biomass/(bulkDensity)

def avDefoliationBiomass(biomass, cutHeight, bulkDensity) :
    """
    Estimate av biomass for ingestion

    :param biomass: av biomass
    :param cutHeight: default cut height in cutEvent
    :param bulkDensity: bulk density
    :return: av biomass for ingestion
    """
    biomassAfterCut = cutHeight*bulkDensity*10
    return max(0, biomass - biomassAfterCut)

def exeDefoliation(biomass, cut_biomass, area):
    """
    Defoliation method

    :param biomass: av biomass
    :param cut_biomass: biomass removed by cut
    :param area: area studied (i.e. pixel area)
    :return updated: biomass after defoliation
    """
    biomass = biomass - cut_biomass/area
    if(biomass < 0 | np.isnan(biomass)):
        biomass = 0
    return(biomass)

def exeCut(cutHeight, bulkDensity, biomass):
    """
    Realize a cut in order that the average height is under cutHeight.

    :Description: This height is calculated by using the bulkDensity given in parameter

    :param cutHeight: the average height after the cut in m
    :param bulkDensity: the bulk density (biomass after cut = height * 10 * bulk density)
    :return: the biomass taken in kg DM / m^2
    """
    biomassAfterCut = cutHeight*bulkDensity*10
    if(biomassAfterCut < biomass):
        takenBiomass = biomass - biomassAfterCut;
        return(takenBiomass, biomassAfterCut)
    else:
        return(0,biomass)

def exeDefoliationByBiomass(biomass, biomassToIngest):
    """
    Realize a defoliation by providing the biomass to remove.

    :param biomass: av biomass
    :param biomassToIngest: the biomass to remove
    :return: the biomass left kg DM / m^2
    """
    biomass -= biomassToIngest
    return(biomassToIngest)


# Dry Vegetative Functions
def dv_update(gv_gamma,gv_senescent_biomass,lls,kldv,temperature,dv_biomass,dv_avg_age):
    """
    Update Dry Vegetative

    :param gv_gamma: Respiratory C loss during senescence (DV) (1-gv_gamma=dv_gamma)
    :param gv_senescent_biomass: senescene of compartment GV
    :param lls: Leaf lifespan (degreeday)
    :param kldv: Abscission coefficient DV (degreeday)
    :param temperature: temperature
    :param dv_biomass: av DV biomass
    :param dv_avg_age: the average DV age
    :return: the Dry Vegetation biomass
    :return: the average DV age
    """
    abscissionBiomass = mk_dv_abscission(kldv,dv_biomass,temperature,dv_avg_age,lls)
    dv_biomass -= abscissionBiomass
    # at this point the biomass include cut, ingestion and abscission, not growth
    growthBiomass = (1.0-gv_gamma) * gv_senescent_biomass
    if(dv_biomass+growthBiomass > 0):
        dv_avg_age = (max(0, temperature) + dv_avg_age) * (dv_biomass/(dv_biomass+growthBiomass))
    else:
        dv_avg_age = 0

    dv_biomass += growthBiomass
    return(dv_biomass, dv_avg_age)

def mk_dv_abscission(kldv,dv_biomass,temperature,dv_avg_age,lls):
    """
    Compute abscission biomass

    :param lls: Leaf lifespan (degreeday)
    :param kldv: Abscission coefficient DV (degreeday) (Ducroq,1996)
    :param temperature: temperature
    :param dv_biomass: av biomass
    :param dv_avg_age: the average DV age
    :return: abscissionBiomass the abscission biomass
    """
    #method to compute the age of DV for computing abcission of DV
    if (dv_avg_age/lls < 1.0/3.0):
        age = 1
    elif (dv_avg_age/lls < 2.0/3.0):
        age = 2
    else:
        age = 3
    # Compute the abscission for Dead Vegetative part
    if(temperature > 0):
        return(kldv*dv_biomass*temperature*age)
    else:
        return(0)

# Dead Reproductive Functions
def dr_update(gr_gamma,gr_senescent_biomass,st1,st2,temperature,kldr,dr_biomass,dr_avg_age):
    """
    Update compartment Dead Reproductive

    :param gr_gamma: a parameter to compute growth of DR (1-gr_gamma)=dr_gamma
    :param gr_senescent_biomass: Senescence of GR, computed in GR
    :param st1: sum of temperature at the beginning
    :param st2: sum of temperature in the end
    :param temperature: temperature
    :param kldr: basic rates of abscission in DR
    :param dr_biomass: av DR biomass
    :param dr_avg_age: the average DR age
    :return dr_biomass: updated biomass for DR
    :return dr_avg_age: the average DR age
    """
    abscissionBiomass = mk_dr_abscission(kldr,dr_biomass,temperature,dr_avg_age,st1,st2)
    dr_biomass -= abscissionBiomass
    # at this point the biomass include cut, ingestion and abscission, not growth
    growthBiomass = (1-gr_gamma)*gr_senescent_biomass
    if(dr_biomass+growthBiomass > 0):
        #print(temperature,dr_avg_age,dr_biomass,growthBiomass)
        dr_avg_age = max(0, temperature) + dr_avg_age*dr_biomass/(dr_biomass+growthBiomass)
    else:
        dr_avg_age = 0

    dr_biomass += growthBiomass
    return(dr_biomass, dr_avg_age)

def mk_dr_abscission(kldr,dr_biomass,temperature,dr_avg_age,st1,st2):
    """
    Compute abscission biomass

    :param kldr: basic rates of abscission in DR (Ducroq,1996)
    :param biomass: av biomass
    :param temperature: temperature
    :param dr_avg_age: the average DR age
    :param st1: sum of temperature at the beginning
    :param st2: sum of temperature in the end
    :return abscissionBiomass: the abscission biomass
    """
    #method to compute the age of DR for computing abscission of DR
    if (dr_avg_age/(st2-st1) < 1.0/3.0):
        age = 1
    elif (dr_avg_age/(st2-st1) < 2.0/3.0):
        age = 2
    else:
        age = 3
    # Compute abscission for Dead Reproductive
    if(temperature > 0):
        #print(kldr,dr_biomass,temperature,age)
        return(kldr*dr_biomass*temperature*age)
    else:
        return(0)

# Green Vegetative Functions
def gv_update(gro, a2r, lls, temperature, kdv, t0, gv_biomass, gv_avg_age):
    """
    Update Green Vegetation

    :param GRO: in Jouven_2006a.pdf, total growth
    :param a2r: Allocate to reproductive (REP in Jouven_2006a.pdf, reproductive function)
    :param lls: Leaf lifespan (degreeday)
    :param temperature: Temperature
    :param kdv: Senescence coefficient DV (degreeday)
    :param t0: minimum temperature for growth
    :param gv_avg_age: the average GV age
    :return: biomass Updated biomass
    :return: gv_avg_age average GV age
    """
    senescentBiomass = mk_gv_senescence(kdv, gv_biomass, temperature, t0, lls, gv_avg_age)
    gv_biomass -= senescentBiomass

    # at this point the biomass include cut, ingestion and scenescence, not growth
    if (temperature > t0):
        growthBiomass = gro*(1-a2r)
    else:
        growthBiomass = 0

    if(gv_biomass+growthBiomass > 0):
        gv_avg_age = (max(0, temperature) + gv_avg_age) * (gv_biomass/(gv_biomass+growthBiomass))
    else:
        gv_avg_age = 0

    gv_biomass += growthBiomass
    #print(t0, temperature, senescentBiomass, gv_biomass, gv_avg_age, a2r, gro)

    return(gv_biomass, gv_avg_age, senescentBiomass)

def mk_gv_senescence(kgv,gv_biomass,temperature,t0,lls,gv_avg_age):
    """
    Extract about 2-6% (kDV=0.002, T=10C, gv_fAge=[1-3]) of gv_biomass as senescent

    :param kGV: Senescence coefficient (degreeday) (Ducroq,1996)
    :param gv_biomass: the Green Vegetation biomass
    :param temperature: Temperature
    :param t0: minimum temperature for growth
    :param lls: Leaf lifespan (degreeday)
    :param gv_avg_age: the average GV age
    :return: senescentBiomass the biomass that is senescent
    """
    #method to compute the age of GV for computing senescene of GV
    if (gv_avg_age/lls < 1.0/3.0):
        age = 1
    elif (gv_avg_age/lls < 1):
        age = 3 * gv_avg_age / lls
    else:
        age = 3
    # Compute senescence of GV
    if(temperature > t0):
        return(kgv*gv_biomass*temperature*age)
    elif(temperature < 0):
        return(kgv*gv_biomass*abs(temperature))
    else:
        return(0)

# Green Reproductive Functions
def gr_update(temperature, a2r, gro, st1, st2, kdr, lls, rhogr, t0, gr_biomass, gr_avg_age):
    """
    Update Green Reproductive

    :param temperature: temperature
    :param a2r: allocate to reproductive (REP in Jouven_2006a.pdf, reproductive function)
    :param GRO: in Jouven_2006a.pdf, total growth
    :param st1: Onset of reproductive growth (degreeday)
    :param st2: End of reproductive growth (degreeday)
    :param kdr: basic rates of  in compartment GR
    :param lls: Leaf lifespan (degreeday)
    :param rhogr: Volume GR (g m-3)
    :param t0: minimum temperature for growth
    :param gr_biomass: the av GR biomass
    :param gr_avg_age: the average GR age
    :return: gr_biomass Updated GR biomass
    :return: gr_avg_age the average GR age
    """
    senescentBiomass = mk_gr_senescence(kdr,gr_biomass,temperature,t0,lls,gr_avg_age,st1,st2)
    gr_biomass -= senescentBiomass
    #print("senescentBiomass: = %.2f" % (senescentBiomass))
    # at this point the biomass include cut, ingestion and scenescence, not growth
    if (temperature > t0):
        growthBiomass = gro*(a2r)
        #print("growthBiomass: t>t0 = %.2f" % (growthBiomass))
    else:
        growthBiomass = 0
        #print("growthBiomass: t<t0 = %.2f" % (growthBiomass))

    if(gr_biomass+growthBiomass > 0):
        gr_avg_age = (max(0, temperature) + gr_avg_age) * (gr_biomass/(gr_biomass+growthBiomass))
    else:
        gr_avg_age = 0

    gr_biomass += growthBiomass
    return(gr_biomass, gr_avg_age, senescentBiomass)

def mk_gr_senescence(kdr,gr_biomass,temperature,t0,lls,gr_avg_age,st1,st2):
    """
    Make the green reproductive fraction senescence

    :param kGV: Senescence coefficient DV (degreeday)
    :param temperature: Temperature
    :param lls: Leaf lifespan (degreeday)
    :param t0: minimum temperature for growth
    :param gr_avg_age: the average GR age
    :param gr_biomass: the biomass available for GR
    :param st1: Onset of reproductive growth (degreeday)
    :param st2: End of reproductive growth (degreeday)
    :return: senescentBiomass the senescent biomass
    """
    #method to compute the age of GR for computing senescene of GR
    if(gr_avg_age/(st2-st1) < 1.0/3.0):
        age = 1
    elif(gr_avg_age/(st2-st1) < 1.0):
        age = (3*gr_avg_age/(st2-st1))
    else:
        age = 3
    # Compute senescence of GV
    if(temperature > t0):
        # T=10C kdr=0.001 gr_fAge=[1-3] => 1-3% of gr_biomass
        return(kdr*gr_biomass*temperature*age)
    elif(temperature < 0):
        return(kdr*gr_biomass*abs(temperature))
    else:
       return(0)

###########################################################################################
# Nutrition Index                   #double ni
# water reserves WR                 #double waterReserve
# Compartment green vegetative      #CompartmentGreenVegetative cGV
# Compartment green reproductive    #CompartmentGreenReproductive cGR
# Compartment dry vegetative        #CompartmentDryVegetative cDV
# Compartment dry reproductive      #CompartmentDryReproductive cDR
# Indicate if the cell was previously cut during a certain period   #boolean isCut
# Cut tag shows if there is a cut event                             #boolean isHarvested
# Cut tag shows if there is a grazed event                          #boolean isGrazed
# Sum of GRO                        #double sumGRO
# GRO                               #double gro

def getHeight(gv_avg_h, gr_avg_h, dv_avg_h, dr_avg_h):
    """
    Return the height of this cell

    :param gv_avg_h: Green vegetation average height
    :param gr_avg_h: Green reproductive average height
    :param dv_avg_h: Dry vegetation average height
    :param dr_avg_h: Dry reproductive average height
    :return: the maximum height of the 4 cs
    """
    return max(max(gv_avg_h, gr_avg_h),np.max(dv_avg_h, dr_avg_h))

def cut(cutHeight, rhogv, rhodv, rhogr, rhodr, gvb, dvb, grb, drb, cellSurface, isHarvested):
    """
    Realize the harvest on each c. If the amount of cut biomass is not null, then the flag isHarvested is set to True

    :param cutHeight: the height of the cut (m)
    :param rhogv: rho green vegetation
    :param rhodv: rho dry vegetation
    :param rhogr: rho green reproduction
    :param rhodr: rho dry reproduction
    :param gvb:  the biomass of Green Vegetation
    :param dvb:  the biomass of Dry Vegetation
    :param grb:  the biomass of Green Reproductive
    :param drb:  the biomass of Dry Reproductive
    :param cellSurface: Surface of the pixel (Ha)
    :param isHarvested: Status flag indicating harvest happened
    :return: isHarvested Status flag indicating harvest happened
    :return: the total amount of biomass cut (in kg DM)
    :return: the amount of GV biomass cut (in kg DM)
    :return: the amount of DV biomass cut (in kg DM)
    :return: the amount of GR biomass cut (in kg DM)
    :return: the amount of DR biomass cut (in kg DM)
    """
    # exeCut returns harvested biomass in [kg DM m-2]
    gv_h, gv_b = exeCut(rhogv, cutHeight, gvb)
    dv_h, dv_b = exeCut(rhodv, cutHeight, dvb)
    gr_h, gr_b = exeCut(rhogr, cutHeight, grb)
    dr_h, dr_b = exeCut(rhodr, cutHeight, drb)

    # sum of harvested biomass [kg DM m-2]
    sumBiomassHarvested = gv_h + dv_h + gr_h + dr_h

    if(sumBiomassHarvested > 0):
        isHarvested = True

    return(isHarvested,sumBiomassHarvested*cellSurface, gv_b, dv_b, gr_b, dr_b)

def mk_env(meanTenDaysT, t0, t1, t2, sumT, ni, pari, alphapar, pet, waterReserve, waterHoldingCapacity):
    """
    Environemental stress

    :param meanTenDaysT: the mean of the ten days of temperature
    :param t0: minimum temperature for growth
    :param t1: sum of temperature at the beginning (growth activation threshold)
    :param t2: sum of temperature in the end (growth decline threshold)
    :param sumT: sum of temperatures
    :param ni: Nutritional index of pixel -NNI
    :param pari: Photosynthetic radiation incident (PARi)
    :param alphapar: the Light Use Interception
    :param pet: potential evapotranspiration
    :param waterReserve: reserve of water in the soil
    :param waterHoldingCapacity: capacity of the soil to hold a certain volume of water
    :return: the environmental stress
    """
    return(fTemperature(meanTenDaysT, t0, t1, t2) * ni * fPARi(pari, alphapar) * fWaterStress(waterReserve, waterHoldingCapacity, pet))

def getTotalBiomass(gv_biomass, dv_biomass, gr_biomass, dr_biomass):
    """
    Return the total biomass of the cell (by adding the biomass of the 4 cs)

    :param gv_biomass: the Green Vegetation biomass
    :param dv_biomass: the Dry Vegetation biomass
    :param gr_biomass: the Green Reproduction biomass
    :param dr_biomass: the Dry Reproduction biomass
    :return: total biomass
    """
    return (gv_biomass + dv_biomass + gr_biomass + dr_biomass)

def fTemperature(meanTenDaysT, t0, t1, t2):
    """
    fraction of temperature to compute ENV

    :param meanTenDaysT: the mean of the ten days of temperature
    :param t0: minimum temperature for growth
    :param t1: sum of temperature at the beginning (growth activation threshold)
    :param t2: sum of temperature in the end (growth decline threshold)
    :param sumT: sum of temperatures
    :return: the value given by the temperature f
    """
    if(meanTenDaysT < t0 or meanTenDaysT >= 40):
        return 0
    elif (meanTenDaysT >= t0 and meanTenDaysT < t1):
        return (meanTenDaysT - t0) / (t1 - t0)
    elif(meanTenDaysT >= t1 and meanTenDaysT < t2):
        return 1
    else:
        return (40 - meanTenDaysT) / (40 - t2)

def fsea(maxsea, minsea, sumT, st2, st1):
    """
    Function for seasonality (SEA) to compute the Potential Growth

    :param maxsea: growth increase in summer
    :param minsea: growth increase in winter
    :param sumT: sum of temperature
    :param st1: sum of temperature at the beginning of growth
    :param st2: sum of temperature in the end of growth
    :return: the value given by the sea f
    """
    if(sumT < 200 or sumT >= st2):
        return minsea
    elif ( sumT < st1 - 200):
        return minsea+(maxsea-minsea)*(sumT-200) / (st1 - 400)
    elif (sumT < st1 - 100):
        return maxsea
    else:
        return maxsea+(minsea-maxsea)*(sumT - st1 + 100) / (st2 - st1 + 100)

def fPARi(pari, alphapar):
    """
    Function of PAR insterception (PARi) to compute ENV

    :param pari: Photosynthetic radiation incident (PARi)
    :param alphapar: the Light Use Interception
    :return: the value given by the PARi [0-1]
    """
    if(pari < 5 ):
        return(1)
    else:
        return(max(1-alphapar*(pari - 5),0))

def fWaterStress(waterReserve, waterHoldingCapacity, pet):
    """
    fraction of water stess to compute ENV

    :param waterReserve: reserve of water in the soil
    :param waterHoldingCapacity: capacity of the soil to hold a certain volume of water
    :param pet: potential evapotranspiration
    :return: the value given by the waterstress f
    """
    waterStress = min(waterReserve/waterHoldingCapacity, 1)
    if(pet <= 3.8):
        if(waterStress<=0.2):
            return 4 * waterStress
        elif (waterStress <= 0.4):
            return 0.75 * waterStress + 0.65
        elif (waterStress <= 0.6 ):
            return 0.25 * waterStress + 0.85
        else:
            return 1

    elif(pet <= 6.5):
        if(waterStress<=0.2):
            return 2 * waterStress
        elif (waterStress <= 0.4):
            return 1.5 * waterStress + 0.1
        elif (waterStress <= 0.6 ):
            return waterStress + 0.3
        elif (waterStress <= 0.8 ):
            return 0.5 * waterStress + 0.6
        else:
            return 1

    else:
        return waterStress

def rep(ni):
    """
    Replace the value of NI (Nutrition Index (Belanger et al., 1992))

    :param ni: The Nutrition Index (Belanger et al., 1992)
    :return: the value of the rep f
    """
    return(0.25+((0.75*(ni-0.35)) / 0.65))

def pgro(pari, ruemax, pctlam, sla, gv_biomass, lai):
    """
    Compute and return potential growth

    PGRO = PAR_i * RUE_max * (1-exp(-0.6 * LAI) ) * 10

    :param pari: the incident PAR
    :param ruemax: the maximum Radiation Use Efficiency
    :param pctlam: % leaf of laminae in Green Vegetation
    :param sla: the specific leaf area (m2 g-1)
    :param gv_biomass: the Green Vegetation biomass
    :param lai: the LAI from remote sensing (if available)
    :return: the calculated pGRO (kg DM ha-1)
    """
    if(int(lai) == 0):
        try:
            lai = sla * pctlam * (gv_biomass/10)
        except:
            # In case of input malfunction
            lai = sla * pctlam * 1.0

    lightInterceptionByPlant = (1-np.exp(-0.6*lai))
    pgro = (pari*ruemax*lightInterceptionByPlant*10)
    return(pgro)

def fclai(pctlam, sla, gv_biomass):
    """
    Compute and return the leaf area index

    :param pctlam: % leaf of laminae in Green Vegetation
    :param sla: the specific leaf area (m2 g-1)
    :param gv_biomass: the Green Vegetation biomass
    :return: the calculated lai
    """
    return(sla * (gv_biomass/10) * pctlam)

def aet(pet, pctlam, sla, gv_biomass, waterReserve, waterHoldingCapacity, lai):
    """
    Return the actual evapotranspiration (AET)

    :param pet: the daily potential evapotranspiration (PET)
    :param pctlam: % leaf of laminae in Green Vegetation
    :param sla: the specific leaf area (m2 g-1)
    :param gv_biomass: the Green Vegetation biomass
    :param waterReserve: reserve of water in the soil
    :param waterHoldingCapacity: capacity of the soil to hold a certain volume of water
    :return: the actual evapotranspiration (AET)
    """
    if(int(lai) == 0):
        lai = sla * pctlam * (gv_biomass/10)
        #print("aet mk LAI: LAI = %.2f" %(lai))

    lightInterceptionByPlant = (1-np.exp(-0.6*lai))
    pt = pet * lightInterceptionByPlant
    pe = pet - pt
    ta = pt * fWaterStress(waterReserve, waterHoldingCapacity, pet)
    ea = pe * min(waterReserve/waterHoldingCapacity, 1)
    return(ta+ea)

def updateSumTemperature(temperature, t0, sumT, tbase):
    """
    Add the daily temperature to the sum temperature if the daily one is positive

    :param temperature: temperature
    :param t0: minimum temperature for growth
    :param sumT: actual sum of temperature
    :param tbase: base temperature (substracted each day for the calculation of the ST)
    :param currentDay: the current doy
    :result: sum of temperature
    """
    #TODO return DOY in doc, but return sumT in code O_O ?????
    if(temperature >= t0):
        sumT += np.max(temperature - tbase, 0)
    return(sumT)

def getAvailableBiomassForCut(gv_biomass, dv_biomass, gr_biomass, dr_biomass, cutHeight, rhogv, rhodv, rhogr, rhodr):
    """
    Return the amount of biomass av for cut

    :param gv_biomass: biomass of Green Vegetation
    :param dv_biomass: biomass of Dry Vegetation
    :param gr_biomass: biomass of Green Reproduction
    :param dr_biomass: biomass of Dry Reproduction
    :param cutHeight: height of the cut
    :param rhogv: Volume VV (g m-3)
    :param rhodv: Volume DV (g m-3)
    :param rhogr: Volume GR (g m-3)
    :param rhodr: Volume DR (g m-3)
    :return: the amount of biomass av for cut
    """
    avDefoliationBiomassGV = avDefoliationBiomass(gv_biomass, cutHeight, rhogv)
    avDefoliationBiomassDV = avDefoliationBiomass(dv_biomass, cutHeight, rhodv)
    avDefoliationBiomassGR = avDefoliationBiomass(gr_biomass, cutHeight, rhogr)
    avDefoliationBiomassDR = avDefoliationBiomass(dr_biomass, cutHeight, rhodr)

    # print(avDefoliationBiomassGV, avDefoliationBiomassDV, avDefoliationBiomassGR, avDefoliationBiomassDR, dv_biomass, rhogv)
    return(avDefoliationBiomassGV + avDefoliationBiomassDV + avDefoliationBiomassGR + avDefoliationBiomassDR)

def defoliation(gv_biomass, dv_biomass, gr_biomass, dr_biomass, cutHeight, rhogv, rhodv, rhogr, rhodr, maxAmountToIngest):
    """
    Defoliation method

    :param gv_biomass: biomass of Green Vegetation
    :param dv_biomass: biomass of Dry Vegetation
    :param gr_biomass: biomass of Green Reproduction
    :param dr_biomass: biomass of Dry Reproduction
    :param cutHeight: height of the cut
    :param rhogv: Volume VV (g m-3)
    :param rhodv: Volume DV (g m-3)
    :param rhogr: Volume GR (g m-3)
    :param rhodr: Volume DR (g m-3)
    :param maxAmountToIngest: The maximum amount of ingest
    :return: the sum of ingested biomass
    """
    avDefoliationBiomassGV = avDefoliationBiomass(gv_biomass, cutHeight, rhogv)
    avDefoliationBiomassDV = avDefoliationBiomass(dv_biomass, cutHeight, rhodv)
    avDefoliationBiomassGR = avDefoliationBiomass(gr_biomass, cutHeight, rhogr)
    avDefoliationBiomassDR = avDefoliationBiomass(dr_biomass, cutHeight, rhodr)

    sumAvailable = avDefoliationBiomassGV + avDefoliationBiomassDV + avDefoliationBiomassGR + avDefoliationBiomassDR
    sumBiomassIngested = 0
    if(sumAvailable > 0):
        if(sumAvailable <= maxAmountToIngest):
            sumBiomassIngested = exeDefoliationByBiomass(avDefoliationBiomassGV, maxAmountToIngest) + exeDefoliationByBiomass(avDefoliationBiomassDV, maxAmountToIngest) + exeDefoliationByBiomass(avDefoliationBiomassGR, maxAmountToIngest) + exeDefoliationByBiomass(avDefoliationBiomassDR, maxAmountToIngest)
        else:
            sumBiomassIngested = exeDefoliationByBiomass(maxAmountToIngest * avDefoliationBiomassGV/sumAvailable, maxAmountToIngest) + exeDefoliationByBiomass(maxAmountToIngest * avDefoliationBiomassDV/sumAvailable, maxAmountToIngest) + exeDefoliationByBiomass(maxAmountToIngest * avDefoliationBiomassGR/sumAvailable, maxAmountToIngest) + exeDefoliationByBiomass(maxAmountToIngest * avDefoliationBiomassDR/sumAvailable, maxAmountToIngest)

    return(sumBiomassIngested)

def greenLimbsMass(gv_gamma, gv_biomass):
    """
    Calculation of mass of green limbs for the cell

    :param gv_gamma: fraction of green limbs in biomass
    :param gv_biomass: biomass of Green Vegetation
    :return: mass of green limbs
    """
    return (gv_gamma * gv_biomass)

def getOMDgv(gv_min_omd, gv_max_omd, gv_avg_age, lls):
    """
    Compute the Green Vegetation actual Organic Matter Digestibility

    :param gv_min_omd: The minimum Green Vegetation Org. Mat. Digestibility
    :param gv_max_omd: The maximum Green Vegetation Org. Mat. Digestibility
    :param gv_avg_age: The average age of the Green Vegetation
    :param lls: the leaf lifespan (degree Celsius per day-1)
    :return: the Green Vegetation Organic Matter Digestibility
    """
    return max(gv_min_omd, gv_max_omd - gv_avg_age * (gv_max_omd - gv_min_omd) / lls)

def getOMDgr(gr_min_omd, gr_max_omd, gr_avg_age, st1, st2):
    """
    Compute the Green Reproduction actual Organic Matter Digestibility

    :param gr_min_omd: The minimum Green Reproduction Org. Mat. Digestibility
    :param gr_max_omd: The maximum Green Reproduction Org. Mat. Digestibility
    :param gr_avg_age: The average age of the Green Reproduction
    :param st1: sum of temperature to begin vegeative activity
    :param st2: sum of temperature to end vegetative activity
    :return: the Green Vegetation Organic Matter Digestibility
    """
    return max(gr_min_omd, gr_max_omd - gr_avg_age * (gr_max_omd - gr_min_omd) / (st2 - st1))

def getSumTemperature(weather, doy, t0):
    """
    Return the sum temperature corresponding to the DOY

    :param weather: the weather array
    :param doy: the day of year wanted [1-366]
    :param t0: minimum temperature for growth
    :return: the sum temperature above t0 corresponding to the DOY
    """
    sumTemperature = 0
    for i in range(doy):
        if(weather[i][1] > t0):
            sumTemperature += (weather[i][1] - t0)

    return(sumTemperature)

DEFAULT_CUT_HEIGHT = 0.05

def modvege(params, weather, startdoy, enddoy, sumT_offset, reset=None):
    """
    **Mod Vege** model as a function

    :Warning: This model cannot regenerate Reproductive Growth after a cut !

    :Reference: Jouven, M., Carrère, P. and Baumont, R., 2006. Model predicting dynamics of biomass, structure and digestibility of herbage in managed permanent pastures. 1. Model description. Grass and forage science, 61(2), pp.112-124.

    :param params: parameters of this run
    :param weather: weather data (and grass cut and grazing)
    :param startdoy: day of year when the simulation starts
    :param enddoy: day of year when simulation stops
    :return: Green Vegetative biomass (kg DM ha-1)
    :return: Dead Vegetative biomass (kg DM ha-1)
    :return: Green Reproductive biomass (kg DM ha-1)
    :return: Dead Reproductive biomass (kg DM ha-1)
    :return: Harvested biomass (kg DM ha-1)
    :return: Ingested biomass (kg DM ha-1)
    :return: GRO biomass (kg DM ha-1)
    :return: Available Biomass for (kg DM ha-1)
    """
    #######################################################
    # Load input parameters into variables
    #######################################################
    #Onset of reproductive growth (degreeday)
    st1 =              params[0]
    #print("st1=%.2f (=600)" % (st1))
    #End of reproductive growth (degreeday)
    st2 =              params[1]
    #print("st2=%.2f (=1200)" % (st2))
    #Initial Nutritional index of cell
    ni =          params[2]
    #print("ni=%.2f (=0.9)" % (ni))
    #Soil water-holding capacity (mm)
    waterHoldingCapacity = params[3]
    #print("whc=%.2f (=200)" % (waterHoldingCapacity))
    #Soil water reserve (mm)
    waterReserve =  params[4]
    #print("wr=%.2f (=60)" % (waterReserve))
    #Growth increase in winter
    minsea =          params[5]
    #print("minsea=%.2f (=0.8)" % (minsea))
    #Growth increase in summer
    maxsea =          params[6]
    #print("maxsea=%.2f (=1.2)" % (maxsea))
    #Biomass of GV (kg ha-1)
    wgv =  params[7]
    #print("ibgv=%.2f (=750)" % (wgv))
    #Light Use Interception
    alphapar =          params[8]
    #print("alphapar=%.2f (=0.044)" % (alphapar))
    #Temperature threshold: photosynthesis activation (degC)
    t0 =              params[9]
    #print("t0=%.2f (=4)" % (t0))
    #Temp threshold: stable growth (degC)
    t1 =              params[10]
    #print("t1=%.2f (=10)" % (t1))
    #Temp threshold: growth decline (degC)
    t2 =              params[11]
    #print("t2=%.2f (=20)" % (t2))
    #beta_T
    betaT =              params[12]
    #print("betaT=%.2f (=0.05)" % (betaT))
    #b_IN
    b_IN =              params[13]
    #print("b_IN=%.2f (=0.025)" % (b_IN))
    #Specific leaf area (m2 g-1)
    sla =              params[14]
    #print("sla=%.3f (=0.033)" % (sla))
    #Leaf lifespan (degreeday)
    lls =              params[15]
    #print("lls=%.2f (=500)" % (lls))
    #Volume GV (g m-3)
    rhogv =              params[16]
    #print("rhogv=%.2f (=850)" % (rhogv))
    #% leaf of laminae in GV
    pctlam =      params[17]
    #print("pctlam=%.2f (=0.68)" % (pctlam))
    #Biomass of GR (kg ha-1)
    wgr =              params[18]
    #print("wgr=%.2f (=0)" % (wgr))
    #Value of ALLOC at NI=0
    allocNI =          params[19]
    #print("allocni=%.2f (=0.2)" % (allocNI))
    #max of fNI
    maxFNI =          params[20]
    #print("maxFNI=%.2f (=0.9)" % (maxFNI))
    #Volume GR (g m-3)
    rhogr =              params[21]
    #print("rhogr=%.2f (=300)" % (rhogr))
    #Biomass of DV (kg ha-1)
    wdv =              params[22]
    #print("wdv=%.2f (=1200)" % (wdv))
    #Senescence coefficient DV (degreeday)  ######## Paper mentions this param as Kgv
    kdv =              params[23]
    #print("kdv=%.3f (=0.002)" % (kdv))
    #Abscission coefficient DV (degreeday)
    kldv =                  params[24]
    #print("kldv=%.3f (=0.001)" % (kldv))
    #Volume DV (g m-3)
    rhodv =                 params[25]
    #print("rhodv=%.2f (=500)" % (rhodv))
    #Biomass of DR (kg ha-1)
    wdr =                   params[26]
    #print("wdr=%.2f (=500)" % (wdr))
    #Senescence coefficient DR (degreeday)  ######## Paper mentions this param as Kgr
    kdr =                   params[27]
    #print("kdr=%.3f (=0.001)" % (kdr))
    #Abscission coefficient DR (degreeday)
    kldr =                  params[28]
    #print("kldr=%.4f (=0.0005)" % (kldr))
    #Volume DR (g m-3)
    rhodr =                 params[29]
    #print("rhodr=%.2f (=150)" % (rhodr))
    #Initial value of age of compartment GV
    gv_init_age =             params[30]
    #print("initagegv=%.2f (=100)" % (gv_init_age))
    #Initial value of age of compartment GR
    gr_init_age =             params[31]
    #print("initagegr=%.2f (=2000)" % (gr_init_age))
    #Initial value of age of compartment DV
    dv_init_age =             params[32]
    #print("initagedv=%.2f (=300)" % (dv_init_age))
    #Initial value of age of compartment DR
    dr_init_age =             params[33]
    #print("initagedr=%.2f (=500)" % (dr_init_age))
    #Max of R.U.E.
    ruemax =                params[34]
    #print("ruemax=%.2f (=3)" % (ruemax))
    #Respiration of green vegetative
    gv_gamma =               params[35]
    #print("gv_gamma=%.2f (=0.4)" % (gv_gamma))
    #Respiration of green reproductive
    gr_gamma =               params[36]
    #print("gr_gamma=%.2f (=0.2)" % (gr_gamma))
    #maximum OMD green veg
    maxOMDgv =              params[37]
    #print("maxOMDgv=%.2f (=0.9)" % (maxOMDgv))
    #minimum OMD green veg
    minOMDgv =              params[38]
    #print("minOMDgv=%.2f (=0.75)" % (minOMDgv))
    #maximum OMD green rep
    maxOMDgr =              params[39]
    #print("maxOMDgr=%.2f (=0.9)" % (maxOMDgr))
    #minimum OMD green rep
    minOMDgr =              params[40]
    #print("minOMDgr=%.2f (=0.65)" % (minOMDgr))
    #mean OMD dry veg
    meanOMDdv =             params[41]
    #print("meanOMDdv=%.2f (=0.45)" % (meanOMDdv))
    #mean OMD dry rep
    meanOMDdr =             params[42]
    #print("meanOMDdr=%.2f (=0.4)" % (meanOMDdr))
    #Pixel area [Ha]
    cellSurface =           params[43]
    #print("cellSurface=%.2f (=0.01)" % (cellSurface))

    #Pixel area [m2]
    cellSurfaceMeter = 10000*cellSurface

    # distance minimum between center of the cell and border of the cell
    r = np.sqrt(6*np.sqrt(3)*cellSurfaceMeter)/6

    # Initialize state parameters
    # This is a status flag changed in lib_cell.updateCell()
    isCut = False
    # This is an actionable flag modified by weather.gcut_height presence
    isHarvested = False
    # This is an actionable flag modified by weather.grazing* presences
    isGrazed = False
    # permanently stop Reproduction after the first Cut (isCut is True)
    # p116, Jouven et al., 2006
    a2rFlag = True
    # Harvested biomass
    harvestedBiomass = 0
    # Harvested biomass
    ingestedBiomass = 0
    # biomass for compartments
    gv_biomass = wgv
    gr_biomass = wgr
    dv_biomass = wdv
    dr_biomass = wdr
    # an==gro: biomass growth
    an = 0.0
    # Allocate to reproductive
    a2r = 0.0
    # senescent biomass for compartments
    gv_senescent_biomass = 0.0
    gr_senescent_biomass = 0.0
    # Average age of grass
    gv_avg_age = gv_init_age
    dv_avg_age = dv_init_age
    gr_avg_age = gr_init_age
    dr_avg_age = dr_init_age

    # Outputs
    # Green Vegetation biomass
    gvb = []
    # Dry Vegetation biomass
    dvb = []
    # Green Reproductive biomass
    grb = []
    # Dry Reproductive biomass
    drb = []
    # GRO biomass
    g = []
    # harvested Biomass
    hb = []
    # ingested Biomass
    ib = []
    # available biomass for cut
    abc = []
    # sum of temperature
    stp = []
    # ages
    gva = []
    gra = []
    dva = []
    dra = []
    # fSEA
    sea = []
    # fTemperature
    ftm = []
    # mk_env
    env = []
    # pGRO
    pgr = []
    # a2r
    atr = []
    # sen 
    sen = []

    # daily loop
    for i in range(startdoy, enddoy, 1):
        #######################################################
        # Load additional input arrays into variables
        #######################################################
        # arr[0][0] = DOY[0] = 1
        # arr[0][1] = Temperature[0] = -0.84125
        temperature = weather[i-1][1]
        # mean Ten Days Temperature
        if (i < 10):
            listA = [weather[i-j][1] for j in range(1,10,1)]
            meanTenDaysT = np.mean(listA)
            ##print(i,listA,meanTenDaysT)
        else:
            listA = [weather[i-j][1] for j in range(10,1,-1)]
            meanTenDaysT = np.mean(listA)
            ##print(i,listA,meanTenDaysT)

        # arr[0][2] = PARi[0] = 2.22092475
        pari = weather[i-1][2]
        ##print("PARi = %.2f" % (pari))
        # arr[0][3] = PP[0] = 0.119
        pmm = weather[i-1][3]
        # arr[0][4] = PET[0] = 0.602689848
        pet = weather[i-1][4]
        # arr[0][5] = ETA[0] = 0.4 [RS data, optional]
        eta = weather[i-1][5]
        # arr[0][6] = LAI[0] = 0.02 [RS data, optional]
        lai = weather[i-1][6]
        # arr[0][7] = gcut_height[0] = 0.0 [default is 0.05 if cut]
        cutHeight = weather[i-1][7]
        # arr[0][8] = grazing_animal_count[0] = 0 [default is 1 for test ]
        grazing_animal_count = weather[i-1][8]
        # arr[0][9] = grazing_avg_animal_weight[0] = 0 [ default is 400 for cow ]
        grazing_avg_animal_weight = weather[i-1][9]
        #######################################################
        # Prepare additional variables
        #######################################################
        #mk sumTemperature Uses t0=0 and not t0
        sumT = getSumTemperature(weather, i, 0.55)
        sumT += sumT_offset
        
        #print(sumT)
        # fSEA array for graphs
        sea.append(fsea(maxsea, minsea, sumT, st2, st1))
        # fTemperature the array for graphs
        ftm.append(fTemperature(meanTenDaysT, t0, t1, t2))

        # Grass cut flag modification if weather file has grass cut for that day
        if(cutHeight != 0.0):
            isHarvested = True
        else:
            isHarvested = False
        # Grazing flag modification if weather file has BOTH animal related values
        if(grazing_animal_count != 0 and grazing_avg_animal_weight != 0):
            isGrazed = True
        else:
            isGrazed = False
        #Reset the flag isCut
        if(isGrazed is False and isHarvested is False):
            isCut = False
        #TODO This variable is not found in the manual/sourcecode, yet is used widely
        correctiveFactorForAn = 1
        # If the Nitrogen Nutrition Index (NI) is below 0.35, force it to 0.35 (Belanger et al., 1994)
        if(ni < 0.35):
            ni = 0.35

        ############################################################################################
        # The model starts here really
        ############################################################################################
        #If ETA from remote sensing not available, then compute it
        if(int(eta) == 0):
            #If LAI from remote sensing not available, then compute it
            if(int(lai) == 0):
                lai = fclai(pctlam, sla, gv_biomass)
            eta = aet(pet, pctlam, sla, gv_biomass, waterReserve, waterHoldingCapacity, lai)
            ##print("ETa computed: %f" % (eta))

        #Compute WR
        waterReserve = min(max(0, waterReserve + pmm - eta), waterHoldingCapacity)
       #print("GV:", gv_biomass, "LAI:", lai, "SLA:", sla, "lam:", pctlam, "water reserve:", waterReserve)
        
        #Compute CUT
        harvestedBiomassPart = 0
        ingestedBiomassPart = 0
        # Are we in vegetative growth period?
        if(sumT > st1 and sumT < st2):
            # Look for flags to indicate mechanical cut
            if(isHarvested):
                # Change status flag
                isCut = True
                # The Holy Grail: The Holy Hand Grenade: "Thou Shalst Make the CUT !"
                isHarvested, harvestedBiomassPart, gv_biomass, dv_biomass, gr_biomass, dr_biomass = cut(cutHeight, rhogv, rhodv, rhogr, rhodr, gv_biomass, dv_biomass, gr_biomass, dr_biomass, cellSurface, isHarvested)

            # Look for flags to indicate livestock ingestion
            if(isGrazed):
                # Change status flag
                isCut = True
                # The Holy Grail: The Holy Hand Grenade: "Thou Shalst be warry of this henceforth wicked rabbit !"
                isGrazed, ingestedBiomassPart = defoliation(gv_biomass, dv_biomass, gr_biomass, dr_biomass, cutHeight, rhogv, rhodv, rhogr, rhodr, maxAmountToIngest, isGrazed)
            # Allocation to reproductive
            a2r = rep(ni)
            #TODO When to change NI, and by how much?
            #NI         A2R     NI=[0.35-1.2] A2R=[0.3-1.23]
            #0.4	    0.30769
            #0.5	    0.42307
            #0.6	    0.53846
            #0.7	    0.65384
            #0.8	    0.76923
            #0.9	    0.88461
            #1	        1
            #1.1	    1.11538
            #1.2	    1.23076
        else:
            # if (sumT < st1 or st2 < sumT)
            a2r = 0

        if(isCut):
            # permanently stop Reproduction
            a2rFlag = True

        if(a2rFlag):
            a2r = 0

        atr.append(a2r)
        # Compute biomass growth
        env.append(mk_env(meanTenDaysT,t0,t1,t2,sumT,ni,pari,alphapar,pet,waterReserve,waterHoldingCapacity))
        pgr.append(pgro(pari,ruemax,pctlam,sla,gv_biomass,lai))

        gro = mk_env(meanTenDaysT,t0,t1,t2,sumT,ni,pari,alphapar,pet,waterReserve,waterHoldingCapacity) \
                * pgro(pari,ruemax,pctlam,sla,gv_biomass,lai) \
                * fsea(maxsea, minsea, sumT, st2, st1) \
                * correctiveFactorForAn

        #egro = mk_env(meanTenDaysT,t0,t1,t2,sumT,ni,pari,alphapar,pet,waterReserve,waterHoldingCapacity)
        #ggro = pgro(pari,ruemax,pctlam,sla,gv_biomass,lai)
        #sgro = fsea(maxsea, minsea, sumT, st2, st1)
        #cgro = correctiveFactorForAn
        #gro = egro * ggro * sgro * cgro
        ##print(gro,egro,ggro,sgro,cgro)

        # Update the state of the Vegetative parts
        # Used t0 = 0 instead of t0 to match output data !
        gv_biomass, gv_avg_age, gv_senescent_biomass = gv_update(gro, a2r, lls, temperature, kdv, 0, gv_biomass, gv_avg_age)
        dv_biomass, dv_avg_age = dv_update(gv_gamma,gv_senescent_biomass,lls,kldv,temperature,dv_biomass, dv_avg_age)

        # Start the Reproductive phase of the vegetation
        gr_biomass, gr_avg_age, gr_senescent_biomass = gr_update(temperature, a2r, gro, st1, st2, kdr, lls, rhogr, t0, gr_biomass, gr_avg_age)
        dr_biomass, dr_avg_age = dr_update(gr_gamma,gr_senescent_biomass,st1,st2,temperature,kldr,dr_biomass, dr_avg_age)
        # If we do not cut the grass, ensure default estimation is created
        if(not isCut):
            cutHeight = DEFAULT_CUT_HEIGHT
        # Compute available biomass for cut (output comparison requirement)
        avBiom4cut = getAvailableBiomassForCut(gv_biomass, dv_biomass, gr_biomass, dr_biomass, cutHeight, rhogv, rhodv, rhogr, rhodr)

        # print(gv_biomass, rhogv, dv_biomass, rhodv,  gr_biomass, rhogr, dr_biomass,rhodr)
        # print(mk_env(meanTenDaysT,t0,t1,t2,sumT,ni,pari,alphapar,pet,waterReserve,waterHoldingCapacity), \
        #       pgro(pari,ruemax,pctlam,sla,gv_biomass,lai), \
        #       fsea(maxsea, minsea, sumT, st2, st1), \
        #       pari, avBiom4cut, gv_biomass
        #      )
        
        ############################################################################################
        # The model stops here really
        ############################################################################################
        # Accumulate harvestedBiomass
        if(isCut):
            harvestedBiomass += abc[-1]
        # Accumulate ingestedBiomass
        ingestedBiomass += ingestedBiomassPart
        # Recover output streams
        gvb.append(gv_biomass)
        dvb.append(dv_biomass)
        grb.append(gr_biomass)
        drb.append(dr_biomass)
        hb.append(harvestedBiomass)
        ib.append(ingestedBiomass)
        g.append(gro)
        abc.append(avBiom4cut)
        stp.append(sumT)
        gva.append(gv_avg_age)
        gra.append(gr_avg_age)
        dva.append(dv_avg_age)
        dra.append(dr_avg_age)

        sen.append(gv_senescent_biomass)
        # reset: {day index: GV}, applied after the outputs of that day are stored
        if reset is not None and i in reset:
            gv_biomass = reset[i]

    return(gvb,dvb,grb,drb,hb,ib,g,abc,stp,gva,gra,dva,dra,sea,ftm,env,pgr,atr,sen)

test_params = {
    'ST1': 800,         
    'ST2': 1650,         
    'NI':  0.75,
    'WHC': 125,
    'WR':  50,
    'minSEA': 0.5,
    'maxSEA': 1.5,
    'W_GV':   0,
    'alpha_PAR': 0.039,
    'T0':  3,
    'T1':  15,
    'T2':  25,
    'beta_T': 0.0,
    'b_IN':   0.0,
    'SLA': 0.033,
    'LLS': 1200,
    'rho_GV': 0,
    'percentLAM': 0.68,
    'W_GR':  0.0,
    'a_IN':  0.0,
    'max_fIN': 0.0,
    'rho_GR':  0,
    'W_DV': 0,
    'K_DV':  0.002,
    'KI_DV': 0.0,
    'rho_DV': 0.0,
    'W_DR': 0,
    'K_DR': 0.0,
    'KI_DR': 0.0,
    'rho_DR': 0,
    'init_AGE_GV': 0.0,
    'init_AGE_GR': 0.0,
    'init_AGE_DV': 0.0,
    'init_AGE_DR': 0.0,
    'RUEmax':  2.5,
    'gammaGV': 0.4,
    'gammaGR': 0.0,
    'maxOMDgv': 0.0,
    'minOMDgv': 0.0,
    'maxOMDgr': 0.0,
    'minOMDgr': 0.0,
    'meanOMDdv': 0.0,
    'meanOMDdr': 0.0,
    'cellSurface': 0.0
}

param_names = list(test_params.keys())


def cal_smape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return 100 * np.mean(
        2 * np.abs(y_pred - y_true) / 
        (np.abs(y_true) + np.abs(y_pred))
    )
    
def model_eval(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    smape = cal_smape(y_true, y_pred)

    return r2, rmse, mae, smape
