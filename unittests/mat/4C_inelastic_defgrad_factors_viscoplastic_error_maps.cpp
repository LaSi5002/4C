// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <gtest/gtest.h>

#include "4C_fem_discretization.hpp"
#include "4C_fem_general_shape_function_type.hpp"
#include "4C_global_data.hpp"
#include "4C_inelastic_defgrad_factors_test_utils.hpp"
#include "4C_io_control.hpp"
#include "4C_io_input_parameter_container.templates.hpp"
#include "4C_io_runtime_csv_writer.hpp"
#include "4C_linalg_fixedsizematrix.hpp"
#include "4C_linalg_fixedsizematrix_generators.hpp"
#include "4C_linalg_serialdensematrix.hpp"
#include "4C_linalg_utils_densematrix_funct.hpp"
#include "4C_mat_elast_couptransverselyisotropic.hpp"
#include "4C_mat_inelastic_defgrad_factors.hpp"
#include "4C_mat_inelastic_defgrad_factors_service.hpp"
#include "4C_mat_material_factory.hpp"
#include "4C_mat_par_bundle.hpp"
#include "4C_mat_so3_material.hpp"
#include "4C_mat_vplast_reform_johnsoncook.hpp"
#include "4C_solid_ele_fibers.hpp"
#include "4C_unittest_utils_assertions_test.hpp"
#include "4C_utils_exceptions.hpp"
#include "4C_utils_singleton_owner.hpp"

#include <mpi.h>
#include <Teuchos_ParameterList.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>


namespace
{
  using namespace FourC;
  namespace ViscoplastUtils = Mat::InelasticDefgradTransvIsotropElastViscoplastUtils;
  namespace AEI =
      Mat::InelasticDefgradTransvIsotropElastViscoplastUtils::AdaptiveEstimateInterpolation;
  using Viscoplast = Mat::InelasticDefgradTransvIsotropElastViscoplast;
  namespace fs = std::filesystem;


  constexpr int NUM_SAMPLES_PER_INCREMENT_DIRECTION = 200;
  constexpr double REL_TOLERANCE_YIELD_STRESS =
      1.0e-2;  // relative tolerance \f$ \kappa \f$ constraining the equivalent stress of starting
               // points wrt (initial) yield stress via \f$ \sigma_{\mathrm{yield}} \, \left(1 -
               // \kappa
               // \right) \le
               // \overline{\sigma}_{\mathrm{init}}  \le \sigma_{\mathrm{yield}}  \f$


  const Core::LinAlg::Matrix<3, 3> UNIT_MATRIX_3x3 = Core::LinAlg::identity_matrix<3>();

  /* The following structs and functions are used to initialize the viscoplastic material.
   */

  struct ReformulatedJohnsonCookParameters
  {
    double strain_rate_prefac = 1.0;
    double strain_rate_exp_fac = 0.014;
    double init_yield_strength = 792.0;
    double isotrop_harden_prefac = 510.0;
    double isotrop_harden_exp = 0.26;
    double ref_temperature = 293.0;
    double melt_temperature = 1000.0;
    double temperature_sens = 1.03;
  };

  struct ViscoplasticMaterialSetup
  {
    ViscoplastUtils::LocalNewtonParams local_newton_params{
        .res_tol = 1.0e-11,
        .incr_tol = 1.0e-11,
        .conv_check = ViscoplastUtils::LocalNewtonConvCheck::residual_and_increment_ratio,
        .diver_cont = ViscoplastUtils::LocalNewtonDiverCont::stop_and_request_step_reduction,
        .max_iter = 100,
        .max_exceedance_fact_res_tol = -1.0,
        .max_exceedance_fact_incr_tol = -1.0,
    };
    AEI::AEIParams adaptive_estimate_interp_params =
        InelasticDefgradFactorsTestUtils::set_up_aei_params();  // default AEI params as shown in
                                                                // the paper
    ViscoplastUtils::LinearizationType linearization_type =
        ViscoplastUtils::LinearizationType::analytic;
    ReformulatedJohnsonCookParameters viscoplastic_law_params{};
    ViscoplastUtils::LocalTimIntAnalysisParams local_timint_analysis_params{
        .analyze_local_timint = false,  // no analysis of local time integration via
                                        // ViscoplastUtils::LocalTimIntAnalysis by default
        .ele_gid = 0,
        .rel_tol_computation_time = -1.0};
    double ref_temperature = 293.0;
  };

  struct ViscoplasticTestMaterial
  {
    std::shared_ptr<Mat::InelasticDefgradTransvIsotropElastViscoplast> material;
    // Keep these params alive because InelasticDefgradTransvIsotropElastViscoplast stores them as
    // a raw pointer.
    std::shared_ptr<Mat::PAR::InelasticDefgradTransvIsotropElastViscoplast> params;
  };

  static constexpr int problem_id = 0;

  ViscoplasticTestMaterial set_up_viscoplastic_material(const ViscoplasticMaterialSetup& setup = {})
  {
    Global::Problem& problem = (*Global::Problem::instance(problem_id));
    static int viscoplastic_law_id = 400;
    ++viscoplastic_law_id;
    static int structural_tensor_strategy_id = 100;
    ++structural_tensor_strategy_id;

    Core::IO::InputParameterContainer material_data;
    material_data.add("FIBER_READER_ID", 5);
    material_data.add("TAYLOR_QUINNEY_COEFFICIENT", 0.0);
    material_data.add("LINEARIZATION", setup.linearization_type);
    material_data.add("MATRIX_EXP_CALC_METHOD", Core::LinAlg::MatrixExpCalcMethod::automatic);
    material_data.add(
        "MATRIX_EXP_DERIV_CALC_METHOD", Core::LinAlg::GenMatrixExpFirstDerivCalcMethod::automatic);
    material_data.add("MATRIX_LOG_CALC_METHOD", Core::LinAlg::MatrixLogCalcMethod::inv_scal_square);
    material_data.add("MATRIX_LOG_DERIV_CALC_METHOD",
        Core::LinAlg::GenMatrixLogFirstDerivCalcMethod::pade_part_fract);
    material_data.add("MAT_BEHAVIOR", ViscoplastUtils::MatBehavior::isotropic);
    material_data.add("TIME_INTEGRATION_HIST_VARS",
        Mat::InelasticDefgradTransvIsotropElastViscoplastUtils::TimIntType::logarithmic);
    material_data.add("VISCOPLAST_LAW_ID", viscoplastic_law_id);
    material_data.add<std::optional<double>>("YIELD_COND_A", 0.0);
    material_data.add<std::optional<double>>("YIELD_COND_B", 0.0);
    material_data.add<std::optional<double>>("YIELD_COND_F", 0.0);
    material_data.group("LOCAL_SUBSTEPPING").add("USE_SUBSTEPPING", false);
    material_data.group("LOCAL_SUBSTEPPING").add("MAX_SUBSTEPPING_HALVE_NUM", 0);
    const auto local_newton_params =
        Mat::InelasticDefgradTransvIsotropElastViscoplastUtils::LocalNewtonParams{
            .res_tol = setup.local_newton_params.res_tol,
            .incr_tol = setup.local_newton_params.incr_tol,
            .conv_check = setup.local_newton_params.conv_check,
            .diver_cont = setup.local_newton_params.diver_cont,
            .max_iter = setup.local_newton_params.max_iter,
            .max_exceedance_fact_res_tol = setup.local_newton_params.max_exceedance_fact_res_tol,
            .max_exceedance_fact_incr_tol = setup.local_newton_params.max_exceedance_fact_incr_tol,
            .line_search = setup.local_newton_params.line_search,
            .use_rate_eliminated_and_inverse_flow_rule_residual =
                setup.local_newton_params.use_rate_eliminated_and_inverse_flow_rule_residual,
        };
    material_data.add("LOCAL_NEWTON", local_newton_params);
    const auto error_registration_settings =
        Mat::InelasticDefgradTransvIsotropElastViscoplastUtils::ErrorRegistrationSettings{
            .register_plastic_strain_incr_overflow = true,
            .max_plastic_strain_incr = 1.0e15,
            .register_plastic_strain_deriv_incr_overflow = false,
            .max_plastic_strain_deriv_incr = -1.0};
    material_data.add("ERROR_REGISTRATION_SETTINGS", error_registration_settings);
    material_data.add("ADAPTIVE_ESTIMATE_INTERPOLATION", setup.adaptive_estimate_interp_params);
    material_data.add("LOCAL_TIMINT_ANALYSIS", setup.local_timint_analysis_params);

    auto material_params =
        std::dynamic_pointer_cast<Mat::PAR::InelasticDefgradTransvIsotropElastViscoplast>(
            std::shared_ptr(Mat::make_parameter(1,
                Core::Materials::MaterialType::mfi_transv_isotrop_elast_viscoplast,
                material_data)));

    Core::IO::InputParameterContainer fiber_reader_data;
    fiber_reader_data.add("ALPHA", 1.0);
    fiber_reader_data.add("BETA", 1.0);
    fiber_reader_data.add("GAMMA", 1.0);
    fiber_reader_data.add("ANGLE", 0.0);
    fiber_reader_data.add("STR_TENS_ID", structural_tensor_strategy_id);
    fiber_reader_data.add<std::string>("STRATEGY", "Standard");
    fiber_reader_data.add<std::string>("DISTR", "none");
    fiber_reader_data.add("C1", 1.0);
    fiber_reader_data.add("C2", 0.0);
    fiber_reader_data.add("C3", 0.0);
    fiber_reader_data.add("C4", 1.0e16);
    fiber_reader_data.add("FIBER", 1);
    fiber_reader_data.add("INIT", 1);
    problem.materials()->insert(structural_tensor_strategy_id,
        Mat::make_parameter(structural_tensor_strategy_id,
            Core::Materials::MaterialType::mes_structuraltensorstratgy, fiber_reader_data));

    auto fiber_reader_params =
        std::dynamic_pointer_cast<Mat::Elastic::PAR::CoupTransverselyIsotropic>(
            std::shared_ptr(Mat::make_parameter(1,
                Core::Materials::MaterialType::mes_couptransverselyisotropic, fiber_reader_data)));
    Mat::Elastic::CoupTransverselyIsotropic fiber_reader{fiber_reader_params.get()};

    Core::IO::InputParameterContainer viscoplastic_law_data;
    viscoplastic_law_data.add(
        "STRAIN_RATE_PREFAC", setup.viscoplastic_law_params.strain_rate_prefac);
    viscoplastic_law_data.add(
        "STRAIN_RATE_EXP_FAC", setup.viscoplastic_law_params.strain_rate_exp_fac);
    viscoplastic_law_data.add(
        "INIT_YIELD_STRENGTH", setup.viscoplastic_law_params.init_yield_strength);
    viscoplastic_law_data.add(
        "ISOTROP_HARDEN_PREFAC", setup.viscoplastic_law_params.isotrop_harden_prefac);
    viscoplastic_law_data.add(
        "ISOTROP_HARDEN_EXP", setup.viscoplastic_law_params.isotrop_harden_exp);
    viscoplastic_law_data.add("REF_TEMPERATURE", setup.viscoplastic_law_params.ref_temperature);
    viscoplastic_law_data.add("MELT_TEMPERATURE", setup.viscoplastic_law_params.melt_temperature);
    viscoplastic_law_data.add("TEMPERATURE_SENS", setup.viscoplastic_law_params.temperature_sens);
    problem.materials()->insert(viscoplastic_law_id,
        Mat::make_parameter(viscoplastic_law_id,
            Core::Materials::MaterialType::mvl_reformulated_Johnson_Cook, viscoplastic_law_data));

    auto viscoplastic_law = std::make_shared<Mat::Viscoplastic::ReformulatedJohnsonCook>(
        problem.materials()->parameter_by_id(viscoplastic_law_id), error_registration_settings);

    std::vector<std::shared_ptr<Mat::Elastic::Summand>> pot_sum_el;
    pot_sum_el.emplace_back(Mat::Elastic::Summand::factory(200));
    std::vector<std::shared_ptr<Mat::Elastic::CoupTransverselyIsotropic>> pot_sum_el_transv_iso;

    // The material stores its parameter object as a raw pointer. Capture the shared parameter
    // object in the deleter so callers may use the returned material directly when they do not
    // need to inspect the params.
    auto viscoplastic_material = std::shared_ptr<Mat::InelasticDefgradTransvIsotropElastViscoplast>(
        new Mat::InelasticDefgradTransvIsotropElastViscoplast(material_params.get(),
            viscoplastic_law, fiber_reader, pot_sum_el, pot_sum_el_transv_iso, 0.0, 0.0),
        [material_params](Mat::InelasticDefgradTransvIsotropElastViscoplast* material)
        { delete material; });

    Discret::Elements::Fibers fibers;
    fibers.element_fibers.emplace_back(Core::LinAlg::Tensor<double, 3>{{0.0, 0.0, 1.0}});
    const int numgp = 1;
    viscoplastic_material->setup(numgp, fibers, {});
    return {.material = viscoplastic_material, .params = material_params};
  }

  /// enum class: yield surface points to be used as starting points for the error maps
  enum class YieldSurfacePoint : std::uint8_t
  {
    tension_only,   ///< tension-only starting point \f$ \Delta_{\mathrm{tension, init}}
                    ///< \neq 0, \ \Delta_{\mathrm{shear, init}} = 0 \f$
    shear_only,     ///< shear-only starting point \f$ \Delta_{\mathrm{tension, init}}
                    ///< = 0, \ \Delta_{\mathrm{shear, init}} \neq 0 \f$
    tension_shear,  ///< combined starting point \f$ \Delta_{\mathrm{tension, init}} =
                    ///< \Delta_{\mathrm{shear, init}} \neq 0 \f$

  };

  //! calculate 2nd Piola-Kirchhoff stress tensor for an
  //! InelasticDefgradTransvIsotropElastViscoplast material and given deformation gradients \p F and
  //! \p iFin (inverse plastic deformation gradient)
  Core::LinAlg::Matrix<3, 3> calculate_2pk_stress(const Core::LinAlg::Matrix<3, 3>& F,
      const Core::LinAlg::Matrix<3, 3>& iFin,
      const Mat::InelasticDefgradTransvIsotropElastViscoplast& material)
  {
    // compute right elastic CG tensor
    Core::LinAlg::Matrix<3, 3> Fe{Core::LinAlg::Initialization::zero};
    Fe.multiply_nn(1.0, F, iFin, 0.0);
    Core::LinAlg::Matrix<3, 3> Ce{Core::LinAlg::Initialization::zero};
    Ce.multiply_tn(1.0, Fe, Fe, 0.0);

    // calculate gamma and delta factors
    Core::LinAlg::Matrix<3, 1> gamma{Core::LinAlg::Initialization::zero};
    Core::LinAlg::Matrix<8, 1> delta{Core::LinAlg::Initialization::zero};
    material.calculate_gamma_delta(Ce, gamma, delta);

    // calculate further required components of the stress tensor
    Core::LinAlg::Matrix<3, 3> C{Core::LinAlg::Initialization::zero};
    C.multiply_tn(1.0, F, F, 0.0);
    Core::LinAlg::Matrix<3, 3> iC{Core::LinAlg::Initialization::zero};
    iC.invert(C);
    Core::LinAlg::Matrix<3, 3> iCin{Core::LinAlg::Initialization::zero};
    iCin.multiply_nt(1.0, iFin, iFin, 0.0);
    Core::LinAlg::Matrix<3, 3> iCinC{Core::LinAlg::Initialization::zero};
    iCinC.multiply_nn(1.0, iCin, C, 0.0);
    Core::LinAlg::Matrix<3, 3> iCinCiCin{Core::LinAlg::Initialization::zero};
    iCinCiCin.multiply_nn(1.0, iCinC, iCin, 0.0);

    // calculate the 2nd PK stress accordingly
    Core::LinAlg::Matrix<3, 3> S{Core::LinAlg::Initialization::zero};
    S.update(gamma(0), iCin, 0.0);
    S.update(gamma(1), iCinCiCin, 1.0);
    S.update(gamma(2), iC, 1.0);

    return S;
  }

  /// struct containing the data tracked for each increment, including relative errors wrt the
  /// reference solution
  struct IncrementFullResults
  {
    /// tension increment \f$ \Delta_{\mathrm{tension}} \f$
    double tension_increment;

    /// total tension increment \f$ \Delta_{\mathrm{tension}} + \Delta_{\mathrm{tension, init}} \f$
    double total_tension_increment;

    /// shear increment \f$ \Delta_{\mathrm{shear}} \f$
    double shear_increment;

    /// total shear increment \f$ \Delta_{\mathrm{shear}} + \Delta_{\mathrm{shear, init}} \f$
    double total_shear_increment;

    /// equivalent stress after applying the increment
    double equiv_stress;

    /// reference equivalent stress computed via subincrementation
    double reference_equiv_stress;

    /// norm of the 2nd Piola-Kirchhoff stress \f$ \left|  \boldsymbol{S} \right| \f$ after
    /// applying the increment
    double second_pk_stress_norm;

    /// norm of the reference 2nd Piola-Kirchhoff stress \f$ \left| \boldsymbol{S}_{*} \right| \f$
    /// computed via subincrementation
    double reference_second_pk_stress_norm;

    /// plastic strain after applying the increment
    double plastic_strain;

    /// reference plastic strain computed via subincrementation
    double reference_plastic_strain;

    /// relative error for the 2nd Piola-Kirchhoff stress: \f$ \left| \boldsymbol{S} -
    /// \boldsymbol{S}_{*}\right| / \left| \boldsymbol{S}_{*} \right| \f$
    double relative_second_pk_stress_error;
  };


  /// initialize runtime csv writer for the error maps
  void init_runtime_csv_writer(Core::IO::RuntimeCsvWriter& runtime_csv_writer)
  {
    runtime_csv_writer.register_data_vector("tension_increment", 1, 16);
    runtime_csv_writer.register_data_vector("total_tension_increment", 1, 16);
    runtime_csv_writer.register_data_vector("shear_increment", 1, 16);
    runtime_csv_writer.register_data_vector("total_shear_increment", 1, 16);
    runtime_csv_writer.register_data_vector("equiv_stress", 1, 16);
    runtime_csv_writer.register_data_vector("reference_equiv_stress", 1, 16);
    runtime_csv_writer.register_data_vector("second_pk_stress_norm", 1, 16);
    runtime_csv_writer.register_data_vector("reference_second_pk_stress_norm", 1, 16);
    runtime_csv_writer.register_data_vector("plastic_strain", 1, 16);
    runtime_csv_writer.register_data_vector("reference_plastic_strain", 1, 16);
    runtime_csv_writer.register_data_vector("relative_second_pk_stress_error", 1, 16);
  }

  /// get output control object to be used for writing csv files
  Core::IO::OutputControl get_output_control()
  {
    const char* output_directory = std::getenv("FOUR_C_ERROR_MAP_OUTPUT_DIR");
    const fs::path test_directory =
        output_directory != nullptr
            ? fs::path(output_directory)
            : fs::path(
                  "/data/ana/workspace/01_Projects/Paper-Time-Integration-of-Viscoplasticity/"
                  "aei-viscoplastic-local-integration/viscoplastic_material_error_maps/"
                  "viscoplastic-material-error-map-csv-files");
    fs::create_directories(test_directory);

    /// control file name (without suffixes)
    const std::string full_filename = (test_directory / "viscoplastic-error-map").string();

    return {MPI_COMM_WORLD, "Structure", Core::FE::ShapeFunctionType::polynomial, "", "",
        full_filename, 3, 0, -1, false, true};
  }

  /// write the determined \p increment_full_results using the \p runtime_csv_writer
  void write_to_csv(const std::vector<IncrementFullResults>& increment_full_results,
      const Core::IO::RuntimeCsvWriter& runtime_csv_writer)
  {
    for (const auto& ires : increment_full_results)
    {
      std::map<std::string, std::vector<double>> output_data;
      output_data["tension_increment"] = {static_cast<double>(ires.tension_increment)};
      output_data["total_tension_increment"] = {static_cast<double>(ires.total_tension_increment)};

      output_data["shear_increment"] = {static_cast<double>(ires.shear_increment)};
      output_data["total_shear_increment"] = {static_cast<double>(ires.total_shear_increment)};

      output_data["equiv_stress"] = {static_cast<double>(ires.equiv_stress)};
      output_data["reference_equiv_stress"] = {static_cast<double>(ires.reference_equiv_stress)};

      output_data["plastic_strain"] = {static_cast<double>(ires.plastic_strain)};
      output_data["reference_plastic_strain"] = {
          static_cast<double>(ires.reference_plastic_strain)};

      output_data["second_pk_stress_norm"] = {static_cast<double>(ires.second_pk_stress_norm)};
      output_data["reference_second_pk_stress_norm"] = {
          static_cast<double>(ires.reference_second_pk_stress_norm)};

      output_data["relative_second_pk_stress_error"] = {
          static_cast<double>(ires.relative_second_pk_stress_error)};

      runtime_csv_writer.write_data_to_file(0, 0, output_data);
    }
  }

  /// specification data for an applied increment
  struct IncrementSpecification
  {
    /// tension increment: \f$ \Delta_{\mathrm{tension}} \f$
    double tension_increment;

    /// shear increment: \f$ \Delta_{\mathrm{shear}} \f$
    double shear_increment;

    /// time step to be used for the increment
    double dt;
  };

  /// output of a subincrementation procedure
  struct SubincrementationOutput
  {
    /// 2nd Piola-Kirchhoff stress tensor \f$ \boldsymbol{S} \f$
    Core::LinAlg::Matrix<3, 3> second_pk_stress_tensor;

    /// equivalent stress \f$ \overline{\sigma} \f$
    double equiv_stress;

    /// plastic strain \f$ \varepsilon_{\text{p}} \f$
    double plastic_strain;
  };

  /*!
   * @brief For a given viscoplastic material in its initial state, this function applies a given
increment using a number of subincrements; the material state is thus constitutively updated.
   *
   * @note Constant incrementation rate \f$ \dot{\Delta} = \frac{\Delta_{\mathrm{tension}}^2 +
\Delta_{\mathrm{shear}}^2}{\Delta t} \f$  is assumed throughout the subincrementation procedure.
Also, at the end of the procedure, the material is in an updated state!
   *
   * @ param[in] viscoplastic_material Viscoplastic material to be utilized -> Current state is used
as the starting point!
   *  @param[in] increment_spec Specification of the applied increment
   *  @param[in] num_subincrements Number of subincrements used to apply the increment
   *  @return Returns the specified output after computing the increment (e.g., stress and plastic
strain); this is optional, and only returned if the computation was successful
   */
  std::optional<SubincrementationOutput> apply_increment_in_subincrements(
      std::shared_ptr<Mat::InelasticDefgradTransvIsotropElastViscoplast>& viscoplastic_material,
      const IncrementSpecification& increment_spec, const unsigned int num_subincrements)
  {
    const double& dt = increment_spec.dt;
    const double& tension_increment = increment_spec.tension_increment;
    const double& shear_increment = increment_spec.shear_increment;

    // get current material state and current deformation gradient to be used for incrementation
    Viscoplast::OverallState current_material_state = viscoplastic_material->save_overall_state();
    Core::LinAlg::Matrix<3, 3> current_defgrad =
        current_material_state.time_step_quantities.current_defgrad[0];

    // declare some variables storing parts of the output or required for output
    Core::LinAlg::Matrix<3, 3> iFinM{Core::LinAlg::Initialization::zero};
    Core::LinAlg::SerialDenseMatrix equiv_stress_output(1, 1);
    Core::LinAlg::SerialDenseMatrix plastic_strain_output(1, 1);


    // perform subincrementation
    double subincrement_dt = dt / num_subincrements;
    Teuchos::ParameterList params_list{};
    Mat::EvaluationContext<3> context{.total_time = &subincrement_dt,
        .time_step_size = &subincrement_dt,
        .xi = {},
        .ref_coords = nullptr};
    for (unsigned int subincrement_count = 1; subincrement_count <= num_subincrements;
        ++subincrement_count)
    {
      // compute deformation gradient after this subincrement
      Core::LinAlg::Matrix<3, 3> defgrad{current_defgrad};
      defgrad(1, 2) += (shear_increment * subincrement_count) / num_subincrements;
      defgrad(2, 2) += (tension_increment * subincrement_count) / num_subincrements;
      const Core::LinAlg::Matrix<3, 3>* defgrad_ptr = &defgrad;

      // try evaluating the subincrement
      try
      {
        // pre-evaluation of the material
        viscoplastic_material->pre_evaluate(params_list, context, 0, 0);

        // evaluate and update
        viscoplastic_material->evaluate_inverse_inelastic_def_grad(
            defgrad_ptr, UNIT_MATRIX_3x3, iFinM);
        viscoplastic_material->evaluate_output_data("equiv_stress", equiv_stress_output);
        viscoplastic_material->evaluate_output_data("plastic_strain", plastic_strain_output);
        viscoplastic_material->update();

        if (subincrement_count == num_subincrements)
        {
          return std::make_optional<SubincrementationOutput>(
              {.second_pk_stress_tensor =
                      calculate_2pk_stress(defgrad, iFinM, *viscoplastic_material),
                  .equiv_stress = equiv_stress_output(0, 0),
                  .plastic_strain = plastic_strain_output(0, 0)});
        }
      }
      catch (...)  // if there is an evaluation error, then ignore this subincrementation
                   // and subincrement again
      {
        return std::nullopt;
      }
    }

    FOUR_C_THROW("You should not be here");
  }


  /// Get deformation gradient \f$ \boldsymbol{F}_{\text{init}} \f$ for a
  /// given \p yield_surface_point; we use simple bisection, starting at \p
  /// increment_upper_bound which will also serve as an upper bound for the bisection
  Core::LinAlg::Matrix<3, 3> get_deformation_gradient_init_plastic_flow(
      const YieldSurfacePoint yield_surface_point, double increment_upper_bound = 1.0,
      const ViscoplasticMaterialSetup& material_setup = {})
  {
    FOUR_C_ASSERT_ALWAYS(increment_upper_bound > 0.0,
        "You should provide an upper increment bound higher than 0.0! Current value: {}",
        increment_upper_bound);

    // initialize a material using AEI which will 'die' at the end of this function
    auto viscoplastic_material = set_up_viscoplastic_material(material_setup).material;
    const Viscoplast::OverallState init_overall_state = viscoplastic_material->save_overall_state();

    // variables required for output
    Core::LinAlg::Matrix<3, 3> iFinM{Core::LinAlg::Initialization::zero};
    Core::LinAlg::SerialDenseMatrix equiv_stress_output(1, 1);

    // perform bisection until solution is found
    double increment_lower_bound = 0.0;
    double applied_increment = increment_upper_bound;
    const double dummy_dt = 1.0;
    unsigned int num_bisections = 0;
    const unsigned int max_num_bisections = 50;
    Teuchos::ParameterList params_list{};
    Mat::EvaluationContext<3> context{
        .total_time = &dummy_dt, .time_step_size = &dummy_dt, .xi = {}, .ref_coords = nullptr};
    while (true)
    {
      ++num_bisections;
      FOUR_C_ASSERT_ALWAYS(num_bisections <= max_num_bisections,
          "The maximum number of bisections {} has been exceeded without finding a solution",
          max_num_bisections);

      viscoplastic_material->reinstate_overall_state(init_overall_state);

      Core::LinAlg::Matrix<3, 3> defgrad = Core::LinAlg::identity_matrix<3>();
      switch (yield_surface_point)
      {
        case YieldSurfacePoint::tension_only:
        {
          defgrad(2, 2) = 1.0 + applied_increment;
          break;
        }
        case YieldSurfacePoint::shear_only:
        {
          defgrad(1, 2) = applied_increment;
          break;
        }
        case YieldSurfacePoint::tension_shear:
        {
          defgrad(2, 2) = 1.0 + applied_increment;
          defgrad(1, 2) = applied_increment;
          break;
        }
        default:
        {
          FOUR_C_THROW("You should not be here for yield surface point {}", yield_surface_point);
        }
      }

      try
      {
        const Core::LinAlg::Matrix<3, 3>* defgrad_ptr = &defgrad;

        viscoplastic_material->pre_evaluate(params_list, context, 0, 0);
        viscoplastic_material->evaluate_inverse_inelastic_def_grad(
            defgrad_ptr, UNIT_MATRIX_3x3, iFinM);
        viscoplastic_material->evaluate_output_data("equiv_stress", equiv_stress_output);
        const double equiv_stress = equiv_stress_output(0, 0);

        if (equiv_stress < (1.0 - REL_TOLERANCE_YIELD_STRESS) *
                               material_setup.viscoplastic_law_params.init_yield_strength)
        {
          // if this is the case when we check the increment upper bound in the first bisection,
          // then we
          // will probably never find a solution, so we throw!
          FOUR_C_ASSERT_ALWAYS(num_bisections > 1,
              "The provided increment upper bound {} leads to an equivalent stress smaller than "
              "what we are looking for! Select a higher value!",
              increment_upper_bound);

          increment_lower_bound = applied_increment;
          applied_increment = 0.5 * (increment_upper_bound + increment_lower_bound);
        }
        else if (equiv_stress > material_setup.viscoplastic_law_params.init_yield_strength)
        {
          increment_upper_bound = applied_increment;
          applied_increment = 0.5 * (increment_upper_bound + increment_lower_bound);
        }
        else
        {
          return defgrad;
        }
      }
      catch (...)
      {
        increment_upper_bound = applied_increment;
        applied_increment = 0.5 * (increment_upper_bound + increment_lower_bound);
      }
    }
  }

  /*!
   * @brief Initializes a viscoplastic material and sets its initial state via the selected yield
   * surface point.
   *
   * @param[in] use_adaptive_estimate_interpolation Whether the AEI should be used.
   * @param[in] yield_surface_point Yield surface point determining the initial state of the
   * material.
   *
   */
  ViscoplasticTestMaterial initialize_material_with_yield_surface_point(
      const bool use_adaptive_estimate_interpolation, const YieldSurfacePoint yield_surface_point,
      ViscoplasticMaterialSetup material_setup = {})
  {
    const Core::LinAlg::Matrix<3, 3> defgrad =
        get_deformation_gradient_init_plastic_flow(yield_surface_point, 1.0, material_setup);

    material_setup.adaptive_estimate_interp_params.use_adaptive_estimate_interpolation =
        use_adaptive_estimate_interpolation;
    if (use_adaptive_estimate_interpolation)
      material_setup.adaptive_estimate_interp_params.estimate_interpolation.starting_point_type =
          AEI::StartingPointType::constant;
    auto viscoplastic_material_and_params = set_up_viscoplastic_material(material_setup);
    auto viscoplastic_material = viscoplastic_material_and_params.material;


    const Core::LinAlg::Matrix<3, 3>* defgrad_ptr = &defgrad;
    const double dummy_dt = 1.0;
    Teuchos::ParameterList params_list{};
    Mat::EvaluationContext<3> context{
        .total_time = &dummy_dt, .time_step_size = &dummy_dt, .xi = {}, .ref_coords = nullptr};
    viscoplastic_material->pre_evaluate(params_list, context, 0, 0);

    Core::LinAlg::Matrix<3, 3> iFinM;
    viscoplastic_material->evaluate_inverse_inelastic_def_grad(defgrad_ptr, UNIT_MATRIX_3x3, iFinM);
    viscoplastic_material->update();  // not strictly necessary, just for consistency here

    return viscoplastic_material_and_params;
  }



  /*
   * @brief Determine the error map for the given viscoplastic material. This material must already
  be set to its yield surface point used subsequently for incrementation.
   *
   * @param[in] viscoplastic_material Viscoplastic material to be used.
   * @param[in] max_tension_increment Maximum tension increment \f$ \Delta_{\mathrm{tension,
  max}} \f$ (from the starting point on).
  * @param[in] max_shear_increment Maximum shear increment \f$ \Delta_{\mathrm{shear,
   max}} \f$ (from the starting point on).
   * @param[in] num_samples Number of equally-spaced samples to take in both directions for
  tension and shear increments.
  * @param[in] incrementation_rate Constant incrementation rate \f$ \dot{\Delta} =
  \frac{\sqrt{\Delta^2_{\mathrm{shear}} + \Delta^2_{\mathrm{tension}}}}{\Delta t} \f$
   *
   */
  std::vector<IncrementFullResults> iso_error_map(
      std::shared_ptr<Mat::InelasticDefgradTransvIsotropElastViscoplast>& viscoplastic_material,
      const double max_tension_increment, const double max_shear_increment,
      const unsigned int num_samples, const double incrementation_rate)
  {
    FOUR_C_ASSERT_ALWAYS(max_tension_increment > 0.0, "Only positive tension increments supported");
    FOUR_C_ASSERT_ALWAYS(max_shear_increment > 0.0, "Only positive shear increments supported");

    // save init state and initialize output storage for viscoplastic material
    const Viscoplast::OverallState init_overall_state = viscoplastic_material->save_overall_state();
    const Core::LinAlg::Matrix<3, 3> defgrad_init =
        init_overall_state.time_step_quantities.current_defgrad[0];

    // compute increment solution for starting point
    const std::optional<SubincrementationOutput> starting_point_solution =
        apply_increment_in_subincrements(viscoplastic_material,
            {.tension_increment = 0.0, .shear_increment = 0.0, .dt = 1.0}, 1);
    FOUR_C_ASSERT_ALWAYS(starting_point_solution, "Starting point must be computable");

    // declare results for all computed increments
    std::vector<IncrementFullResults> error_map_results;

    // setup incrementation / sampling
    const double incremental_step_tension = max_tension_increment / num_samples;
    const double incremental_step_shear = max_shear_increment / num_samples;

    // loop over perturbations
    for (unsigned int s_tension = 0; s_tension <= num_samples; ++s_tension)
    {
      const double tension_increment = incremental_step_tension * s_tension;
      const double total_tension_increment = defgrad_init(2, 2) - 1.0 + tension_increment;
      for (unsigned int s_shear = 0; s_shear <= num_samples; ++s_shear)
      {
        const double shear_increment = incremental_step_shear * s_shear;
        const double total_shear_increment = defgrad_init(1, 2) + shear_increment;

        // log info
        std::cout << std::format(
            "--> using a tension increment of {} and a shear increment of {}\n", tension_increment,
            shear_increment);


        // reinstate initial material state
        viscoplastic_material->reinstate_overall_state(init_overall_state);

        // try evaluating the increment only if it is non-zero
        if (std::max(tension_increment, shear_increment) > 0.0)
        {
          // compute the timestep ensuring a constant incrementation
          const double dt =
              std::sqrt(shear_increment * shear_increment + tension_increment * tension_increment) /
              incrementation_rate;

          // create increment specification
          const IncrementSpecification increment_spec = {
              .tension_increment = tension_increment, .shear_increment = shear_increment, .dt = dt};

          // log info
          std::cout << std::format("--> using a timestep of {}\n", dt);


          const std::optional<SubincrementationOutput> single_increment_solution =
              apply_increment_in_subincrements(viscoplastic_material, increment_spec, 1);
          // dummy output and continue if the single increment could not be computed
          if (not single_increment_solution)
          {
            // log info
            std::cout << std::format("--> evaluation failed \n");

            auto data_current_increment = IncrementFullResults{
                .tension_increment = tension_increment,
                .total_tension_increment = total_tension_increment,
                .shear_increment = shear_increment,
                .total_shear_increment = total_shear_increment,
                .equiv_stress = -1.0,
                .reference_equiv_stress = -1.0,
                .second_pk_stress_norm = -1.0,
                .reference_second_pk_stress_norm = -1.0,
                .plastic_strain = -1.0,
                .reference_plastic_strain = -1.0,
                .relative_second_pk_stress_error = -1.0,
            };
            error_map_results.push_back(data_current_increment);

            continue;
          }

          // log info
          std::cout << std::format("--> evaluation was successful \n");

          // perform reference simulation: adaptive subincrementation of the applied increment
          // until the 2nd Piola-Kirchhoff stress tensor stabilizes to within a specified
          // tolerance
          unsigned int num_subincrements = 2;  // we start subincrementation with 2 increments,
                                               // and increase progressively to 2, 5, 10, 20, ...
          const unsigned int max_num_subincrements = 1.0e5;
          unsigned int num_previous_subincrementations =
              1;  // we already have a subincrementation done with a single increment...
          const double convergence_tol_subincrementation =
              1.0e-2;  // convergence tolerance for the relative stress error which determines the
                       // reference solution subincrementation
          SubincrementationOutput reference_solution_output = single_increment_solution.value();
          while (true)
          {
            FOUR_C_ASSERT_ALWAYS(num_subincrements <= max_num_subincrements,
                "The maximum number of subincrements {} was exceeded without finding a reference "
                "solution",
                max_num_subincrements);


            viscoplastic_material->reinstate_overall_state(init_overall_state);
            // log info
            std::cout << std::format(
                "Subincrementation: using {} subincrements\n", num_subincrements);

            const std::optional<SubincrementationOutput> current_subincrementation_output =
                apply_increment_in_subincrements(
                    viscoplastic_material, increment_spec, num_subincrements);
            if (not current_subincrementation_output)  // unsuccessful subincrementations are
                                                       // simply skipped
            {
              // prepare new subincrementation
              if (num_previous_subincrementations % 3 == 1)
              {
                num_subincrements += (num_subincrements / 2) * 3;
              }
              else
              {
                num_subincrements *= 2;
              }
              ++num_previous_subincrementations;
              continue;
            }

            // verify increment-convergence
            Core::LinAlg::Matrix<3, 3> diff_stress_subincrementation{
                Core::LinAlg::Initialization::zero};
            diff_stress_subincrementation.update(1.0,
                current_subincrementation_output->second_pk_stress_tensor, -1.0,
                reference_solution_output.second_pk_stress_tensor, 0.0);
            const double rel_stress_error =
                diff_stress_subincrementation.norm2() /
                current_subincrementation_output->second_pk_stress_tensor.norm2();
            reference_solution_output =
                current_subincrementation_output
                    .value();  // update as the reference solution here already
            if (rel_stress_error < convergence_tol_subincrementation)
            {
              break;
            }
            else
            {
              // prepare new subincrementation
              if (num_previous_subincrementations % 3 == 1)
              {
                num_subincrements += (num_subincrements / 2) * 3;
              }
              else
              {
                num_subincrements *= 2;
              }
              ++num_previous_subincrementations;
            }
          }


          // append error map data for the specific increment
          Core::LinAlg::Matrix<3, 3> diff_second_pk_stress{Core::LinAlg::Initialization::zero};
          diff_second_pk_stress.update(1.0, single_increment_solution->second_pk_stress_tensor,
              -1.0, reference_solution_output.second_pk_stress_tensor, 0.0);
          const double reference_second_pk_stress_norm =
              reference_solution_output.second_pk_stress_tensor.norm2();
          const double relative_second_pk_stress_error =
              diff_second_pk_stress.norm2() / reference_second_pk_stress_norm;

          auto data_current_increment = IncrementFullResults{.tension_increment = tension_increment,
              .total_tension_increment = total_tension_increment,
              .shear_increment = shear_increment,
              .total_shear_increment = total_shear_increment,
              .equiv_stress = single_increment_solution->equiv_stress,
              .reference_equiv_stress = reference_solution_output.equiv_stress,
              .second_pk_stress_norm = single_increment_solution->second_pk_stress_tensor.norm2(),
              .reference_second_pk_stress_norm = reference_second_pk_stress_norm,
              .plastic_strain = single_increment_solution->plastic_strain,
              .reference_plastic_strain = reference_solution_output.plastic_strain,
              .relative_second_pk_stress_error = relative_second_pk_stress_error};
          error_map_results.push_back(data_current_increment);



          // log info
          std::cout << std::format(
              "Put the following relative_second_pk_stress_error into error_map_results: {} \n",
              error_map_results.back().relative_second_pk_stress_error);
        }
        else
        {
          // log info
          std::cout << "No increment, so we put dummy 0-values...\n";

          const double starting_point_second_pk_stress_norm =
              starting_point_solution->second_pk_stress_tensor.norm2();
          auto data_current_increment = IncrementFullResults{.tension_increment = tension_increment,
              .total_tension_increment = total_tension_increment,
              .shear_increment = shear_increment,
              .total_shear_increment = total_shear_increment,
              .equiv_stress = starting_point_solution->equiv_stress,
              .reference_equiv_stress = starting_point_solution->equiv_stress,
              .second_pk_stress_norm = starting_point_second_pk_stress_norm,
              .reference_second_pk_stress_norm = starting_point_second_pk_stress_norm,
              .plastic_strain = starting_point_solution->plastic_strain,
              .reference_plastic_strain = starting_point_solution->plastic_strain,
              .relative_second_pk_stress_error = 0.0};
          error_map_results.push_back(data_current_increment);
        }
      }
    }


    return error_map_results;
  };

  /*!
   * @brief Helper: generate error map
   *
   * @param[in] output_name Name of the output csv
   * @param[in] use_adaptive_estimate_interpolation Whether the AEI should be used
   * @param[in] yield_surface_point Starting point for the error map generation
   * @param[in] max_tension_increment Maximum tension increment \f$ \Delta_{\mathrm{tension, max}}
   * \f$ (from the starting point on).
  * @param[in] max_shear_increment Maximum shear increment \f$ \Delta_{\mathrm{shear,
   max}} \f$ (from the starting point on).
  * @param[in] incrementation_rate Constant incrementation rate \f$ \dot{\Delta} =
  \frac{\sqrt{\Delta^2_{\mathrm{shear}} + \Delta^2_{\mathrm{tension}}}}{\Delta t} \f$
   *
   */
  void generate_error_map(const std::string& output_name,
      const bool use_adaptive_estimate_interpolation, const YieldSurfacePoint yield_surface_point,
      const double max_tension_increment, const double max_shear_increment,
      const double incrementation_rate, const ViscoplasticMaterialSetup& setup = {})
  {
    auto runtime_csv_writer = Core::IO::RuntimeCsvWriter(0, get_output_control(), output_name);
    init_runtime_csv_writer(runtime_csv_writer);
    auto viscoplastic_material = initialize_material_with_yield_surface_point(
        use_adaptive_estimate_interpolation, yield_surface_point, setup)
                                     .material;
    std::vector<IncrementFullResults> error_map_results =
        iso_error_map(viscoplastic_material, max_tension_increment, max_shear_increment,
            NUM_SAMPLES_PER_INCREMENT_DIRECTION, incrementation_rate);
    write_to_csv(error_map_results, runtime_csv_writer);
  }

  ViscoplasticMaterialSetup thesis_material_setup()
  {
    ViscoplasticMaterialSetup setup;
    setup.local_newton_params.res_tol = 1.0e-9;
    setup.local_newton_params.incr_tol = 1.0e-9;
    return setup;
  }

  ViscoplasticMaterialSetup thesis_reformulated_residual_material_setup(
      const Core::Utils::LineSearch::LineSearchType line_search_type)
  {
    ViscoplasticMaterialSetup setup = thesis_material_setup();
    setup.local_newton_params.use_rate_eliminated_and_inverse_flow_rule_residual = true;
    setup.local_newton_params.line_search = {.type = line_search_type,
        .alpha_init = 1.0,
        .max_iter =
            line_search_type == Core::Utils::LineSearch::LineSearchType::golden_section ? 200 : 20,
        .reduction_factor = 0.5,
        .backtracking = {.max_line_search_iterations = 4},
        .armijo = {.c1 = 1.0e-4},
        .grippo_lampariello_lucidi = {.rho = 1.0e-4, .max_history = 10},
        .golden_section = {.min_alpha = 0.125, .interval_tol = 1.0e-8},
        .recovery_policy = {.strategy = ViscoplastUtils::RecoveryStrategy::treat_as_too_high,
            .individual_contraction_factor = {}}};
    return setup;
  }

  void generate_thesis_tension_only_error_maps(
      const std::string& method, const ViscoplasticMaterialSetup& setup)
  {
    const std::string prefix =
        "thesis_" + method + "_tension_only_yield_point_incrementation_rate_1em3_";
    generate_error_map(
        prefix + "R", false, YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0e-3, setup);
    generate_error_map(prefix + "IC_same_range_as_R", true, YieldSurfacePoint::tension_only, 0.01,
        0.01, 1.0e-3, setup);
    generate_error_map(
        prefix + "IC", true, YieldSurfacePoint::tension_only, 0.1, 0.1, 1.0e-3, setup);
    generate_error_map(prefix + "IC_custom_range", true, YieldSurfacePoint::tension_only, 0.005,
        0.02, 1.0e-3, setup);
  }

  /// Defines the class ("test" fixture) utilized to generate the error maps output to different
  /// csv files.
  class ViscoplasticMaterialErrorMaps : public ::testing::Test
  {
   protected:
    void SetUp() override
    {
      Global::Problem& problem = (*Global::Problem::instance(problem_id));
      Global::Problem::instance()->materials()->set_read_from_problem(problem_id);

      Core::IO::InputParameterContainer elast_pot_svk_data;
      elast_pot_svk_data.add("YOUNG", 2.0e5);
      elast_pot_svk_data.add("NUE", 0.29);
      problem.materials()->insert(200,
          Mat::make_parameter(200, Core::Materials::MaterialType::mes_coupSVK, elast_pot_svk_data));
    }

    Core::Utils::SingletonOwnerRegistry::ScopeGuard guard;
  };


  /// test computation of deformation gradients initializing plastic flow, by verifying whether the
  /// equivalent stress is within the set threshold wrt yield stress, and if the specific tension
  /// and shear components match the chosen yield surface points
  TEST_F(ViscoplasticMaterialErrorMaps, TestGetDeformationGradientsInitPlasticFlow)
  {
    // initialize two materials: one with the reference elastic predictor initialization, and
    // another using the adaptive estimate interpolation
    ViscoplasticMaterialSetup material_setup_elastic_predictor;
    material_setup_elastic_predictor.adaptive_estimate_interp_params
        .use_adaptive_estimate_interpolation = false;
    auto viscoplastic_material_elastic_predictor =
        set_up_viscoplastic_material(material_setup_elastic_predictor).material;

    ViscoplasticMaterialSetup material_setup_aei;
    auto viscoplastic_material_aei = set_up_viscoplastic_material(material_setup_aei).material;

    // variables required for output
    Core::LinAlg::Matrix<3, 3> iFinM{Core::LinAlg::Initialization::zero};
    Core::LinAlg::SerialDenseMatrix equiv_stress_output(1, 1);

    // settings for computation
    const double dummy_dt = 1.0;
    Teuchos::ParameterList params_list{};
    Mat::EvaluationContext<3> context{
        .total_time = &dummy_dt, .time_step_size = &dummy_dt, .xi = {}, .ref_coords = nullptr};

    // perform verifications for both materials
    for (const auto& viscoplastic_material :
        {viscoplastic_material_elastic_predictor, viscoplastic_material_aei})
    {
      const Viscoplast::OverallState initial_material_state =
          viscoplastic_material->save_overall_state();

      for (const YieldSurfacePoint ysp : {YieldSurfacePoint::tension_only,
               YieldSurfacePoint::shear_only, YieldSurfacePoint::tension_shear})
      {
        viscoplastic_material->reinstate_overall_state(initial_material_state);

        const Core::LinAlg::Matrix<3, 3> defgrad = get_deformation_gradient_init_plastic_flow(ysp);
        const Core::LinAlg::Matrix<3, 3>* defgrad_ptr = &defgrad;

        // yield surface point verifications based on the deformation gradient
        switch (ysp)
        {
          case (YieldSurfacePoint::tension_only):
          {
            EXPECT_EQ(defgrad(1, 2), 0.0);
            EXPECT_GE(defgrad(2, 2), 1.001);
            break;
          }
          case (YieldSurfacePoint::shear_only):
          {
            EXPECT_GE(defgrad(1, 2), 0.001);
            EXPECT_EQ(defgrad(2, 2), 1.0);
            break;
          }
          case (YieldSurfacePoint::tension_shear):
          {
            EXPECT_GE(defgrad(1, 2), 0.001);
            EXPECT_EQ(defgrad(2, 2) - 1.0, defgrad(1, 2));
            break;
          }
          default:
          {
            FOUR_C_THROW("You should not be here for yield surface point {}", ysp);
          }
        }

        viscoplastic_material->pre_evaluate(params_list, context, 0, 0);

        viscoplastic_material->evaluate_inverse_inelastic_def_grad(
            defgrad_ptr, UNIT_MATRIX_3x3, iFinM);
        viscoplastic_material->evaluate_output_data("equiv_stress", equiv_stress_output);
        const double equiv_stress = equiv_stress_output(0, 0);

        EXPECT_GE(equiv_stress,
            material_setup_elastic_predictor.viscoplastic_law_params.init_yield_strength *
                (1.0 - REL_TOLERANCE_YIELD_STRESS));
        EXPECT_LE(equiv_stress,
            material_setup_elastic_predictor.viscoplastic_law_params.init_yield_strength);
      }
    }
  }


  /// test initialization of materials using yield surface points
  TEST_F(ViscoplasticMaterialErrorMaps, TestInitializeMaterialWithYieldSurfacePoint)
  {
    for (const bool use_adaptive_estimate_interpolation : {true, false})
    {
      for (const YieldSurfacePoint yield_surface_point : {YieldSurfacePoint::tension_only,
               YieldSurfacePoint::shear_only, YieldSurfacePoint::tension_shear})
      {
        auto viscoplastic_material_and_params = initialize_material_with_yield_surface_point(
            use_adaptive_estimate_interpolation, yield_surface_point);


        Viscoplast::OverallState initial_material_state =
            viscoplastic_material_and_params.material->save_overall_state();

        FOUR_C_EXPECT_NEAR(initial_material_state.time_step_quantities.current_defgrad[0],
            get_deformation_gradient_init_plastic_flow(yield_surface_point), 1.0e-16);
      }
    }
  }

  /// test consistency subincrementation procedure
  TEST_F(ViscoplasticMaterialErrorMaps, TestApplyIncrementInSubincrements)
  {
    // initialize two materials: one with the reference elastic predictor initialization, and
    // another using the adaptive estimate interpolation
    auto viscoplastic_material_elastic_predictor =
        initialize_material_with_yield_surface_point(false, YieldSurfacePoint::tension_only)
            .material;
    auto viscoplastic_material_aei =
        initialize_material_with_yield_surface_point(true, YieldSurfacePoint::tension_only)
            .material;


    // perform verifications for both materials
    for (auto viscoplastic_material :
        {viscoplastic_material_elastic_predictor, viscoplastic_material_aei})
    {
      // save initial state
      const Viscoplast::OverallState initial_material_state =
          viscoplastic_material->save_overall_state();


      // evaluate a given increment using one subincrement; repetition of the procedure should
      // lead to exactly the same result if the initial state is correctly reinstated
      const auto increment_spec =
          IncrementSpecification{.tension_increment = 0.001, .shear_increment = 0.001, .dt = 1.0};
      const std::optional<SubincrementationOutput> increment_output_one_subincrement =
          apply_increment_in_subincrements(viscoplastic_material, increment_spec, 1);
      FOUR_C_ASSERT_ALWAYS(increment_output_one_subincrement.has_value(),
          "This increment should be computable given the specification");

      viscoplastic_material->reinstate_overall_state(initial_material_state);
      const std::optional<SubincrementationOutput> increment_output_one_subincrement_repeated =
          apply_increment_in_subincrements(viscoplastic_material, increment_spec, 1);
      FOUR_C_ASSERT_ALWAYS(increment_output_one_subincrement_repeated.has_value(),
          "This increment should be (re)-computable given the specification");
      FOUR_C_EXPECT_NEAR(increment_output_one_subincrement_repeated->second_pk_stress_tensor,
          increment_output_one_subincrement->second_pk_stress_tensor, 1.0e-16);
      EXPECT_DOUBLE_EQ(increment_output_one_subincrement_repeated->equiv_stress,
          increment_output_one_subincrement->equiv_stress);
      EXPECT_DOUBLE_EQ(increment_output_one_subincrement_repeated->plastic_strain,
          increment_output_one_subincrement->plastic_strain);


      // Computing a full increment using two subincrements, or calculating two subsequent single
      // half-increments with an intermediate material update should give the same result  (same
      // total increment)
      viscoplastic_material->reinstate_overall_state(initial_material_state);
      const std::optional<SubincrementationOutput> increment_output_two_subincrements =
          apply_increment_in_subincrements(viscoplastic_material, increment_spec, 2);
      FOUR_C_ASSERT_ALWAYS(increment_output_two_subincrements.has_value(),
          "This increment should be computable given the specification");


      viscoplastic_material->reinstate_overall_state(initial_material_state);
      auto half_increment_spec =
          IncrementSpecification{.tension_increment = increment_spec.tension_increment / 2.0,
              .shear_increment = increment_spec.shear_increment / 2.0,
              .dt = increment_spec.dt / 2.0};
      const std::optional<SubincrementationOutput> increment_output_first_half_increment =
          apply_increment_in_subincrements(viscoplastic_material, half_increment_spec, 1);
      FOUR_C_ASSERT_ALWAYS(increment_output_first_half_increment.has_value(),
          "This increment should be computable given the specification");

      const std::optional<SubincrementationOutput> increment_output_second_half_increment =
          apply_increment_in_subincrements(viscoplastic_material, half_increment_spec, 1);
      FOUR_C_ASSERT_ALWAYS(increment_output_second_half_increment.has_value(),
          "This increment should be computable given the specification");

      FOUR_C_EXPECT_NEAR(increment_output_two_subincrements->second_pk_stress_tensor,
          increment_output_second_half_increment->second_pk_stress_tensor, 1.0e-16);
      EXPECT_DOUBLE_EQ(increment_output_two_subincrements->equiv_stress,
          increment_output_second_half_increment->equiv_stress);
      EXPECT_DOUBLE_EQ(increment_output_two_subincrements->plastic_strain,
          increment_output_second_half_increment->plastic_strain);
    }
  }


  // Error maps for tension-only yield surface point
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointHighIncrementationRateR)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1e3_R", false,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0e3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointHighIncrementationRateICSameRangeAsR)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1e3_IC_same_range_as_R", true,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0e3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointHighIncrementationRateIC)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1e3_IC", true,
        YieldSurfacePoint::tension_only, 20.0, 20.0, 1.0e3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointHighIncrementationRateICCustomRange)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1e3_IC_custom_range", true,
        YieldSurfacePoint::tension_only, 0.1, 10.0, 1.0e3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointMidIncrementationRateR)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1_R", false,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointMidIncrementationRateICSameRangeAsR)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1_IC_same_range_as_R", true,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointMidIncrementationRateIC)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1_IC", true,
        YieldSurfacePoint::tension_only, 10.0, 10.0, 1.0);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointMidIncrementationRateICCustomRange)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1_IC_custom_range", true,
        YieldSurfacePoint::tension_only, 0.008, 10.0, 1.0e0);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointLowIncrementationRateR)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1em3_R", false,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0e-3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointLowIncrementationRateICSameRangeAsR)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1em3_IC_same_range_as_R", true,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0e-3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointLowIncrementationRateIC)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1em3_IC", true,
        YieldSurfacePoint::tension_only, 0.1, 0.1, 1.0e-3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionOnlyYieldPointLowIncrementationRateICCustomRange)
  {
    generate_error_map("tension_only_yield_point_incrementation_rate_1em3_IC_custom_range", true,
        YieldSurfacePoint::tension_only, 0.005, 0.02, 1.0e-3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapThesisTensionOnlyYieldPointLowIncrementationRateR)
  {
    generate_error_map("thesis_tension_only_yield_point_incrementation_rate_1em3_R", false,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0e-3, thesis_material_setup());
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapThesisTensionOnlyYieldPointLowIncrementationRateICSameRangeAsR)
  {
    generate_error_map(
        "thesis_tension_only_yield_point_incrementation_rate_1em3_IC_same_range_as_R", true,
        YieldSurfacePoint::tension_only, 0.01, 0.01, 1.0e-3, thesis_material_setup());
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapThesisTensionOnlyYieldPointLowIncrementationRateIC)
  {
    generate_error_map("thesis_tension_only_yield_point_incrementation_rate_1em3_IC", true,
        YieldSurfacePoint::tension_only, 0.1, 0.1, 1.0e-3, thesis_material_setup());
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapThesisTensionOnlyYieldPointLowIncrementationRateICCustomRange)
  {
    generate_error_map("thesis_tension_only_yield_point_incrementation_rate_1em3_IC_custom_range",
        true, YieldSurfacePoint::tension_only, 0.005, 0.02, 1.0e-3, thesis_material_setup());
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapsThesisReformulatedResidualTensionOnlyYieldPointLowIncrementationRate)
  {
    generate_thesis_tension_only_error_maps("reformulated_residual",
        thesis_reformulated_residual_material_setup(Core::Utils::LineSearch::LineSearchType::none));
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapsThesisReformulatedResidualErrorAdaptiveNewtonTensionOnlyYieldPointLowIncrementationRate)
  {
    generate_thesis_tension_only_error_maps("reformulated_residual_error_adaptive_newton",
        thesis_reformulated_residual_material_setup(
            Core::Utils::LineSearch::LineSearchType::error_adaptive_newton));
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapsThesisReformulatedResidualArmijoBacktrackingTensionOnlyYieldPointLowIncrementationRate)
  {
    generate_thesis_tension_only_error_maps("reformulated_residual_armijo_backtracking",
        thesis_reformulated_residual_material_setup(
            Core::Utils::LineSearch::LineSearchType::armijo_backtracking));
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapsThesisReformulatedResidualGrippoLamparielloLucidiBacktrackingTensionOnlyYieldPointLowIncrementationRate)
  {
    generate_thesis_tension_only_error_maps(
        "reformulated_residual_grippo_lampariello_lucidi_backtracking",
        thesis_reformulated_residual_material_setup(
            Core::Utils::LineSearch::LineSearchType::grippo_lampariello_lucidi_backtracking));
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapsThesisReformulatedResidualGoldenSectionTensionOnlyYieldPointLowIncrementationRate)
  {
    generate_thesis_tension_only_error_maps("reformulated_residual_golden_section",
        thesis_reformulated_residual_material_setup(
            Core::Utils::LineSearch::LineSearchType::golden_section));
  }


  // Error maps for shear-only yield surface point
  TEST_F(
      ViscoplasticMaterialErrorMaps, TestGenerateErrorMapShearOnlyYieldPointHighIncrementationRateR)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1e3_R", false,
        YieldSurfacePoint::shear_only, 0.01, 0.01, 1.0e3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapShearOnlyYieldPointHighIncrementationRateICSameRangeAsR)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1e3_IC_same_range_as_R", true,
        YieldSurfacePoint::shear_only, 0.01, 0.01, 1.0e3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapShearOnlyYieldPointHighIncrementationRateIC)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1e3_IC", true,
        YieldSurfacePoint::shear_only, 20.0, 20.0, 1.0e3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapShearOnlyYieldPointHighIncrementationRateICCustomRange)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1e3_IC_custom_range", true,
        YieldSurfacePoint::shear_only, 0.1, 10.0, 1.0e3);
  }

  TEST_F(
      ViscoplasticMaterialErrorMaps, TestGenerateErrorMapShearOnlyYieldPointMidIncrementationRateR)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1_R", false,
        YieldSurfacePoint::shear_only, 0.01, 0.01, 1.0);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapShearOnlyYieldPointMidIncrementationRateICSameRangeAsR)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1_IC_same_range_as_R", true,
        YieldSurfacePoint::shear_only, 0.01, 0.01, 1.0);
  }

  TEST_F(
      ViscoplasticMaterialErrorMaps, TestGenerateErrorMapShearOnlyYieldPointMidIncrementationRateIC)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1_IC", true,
        YieldSurfacePoint::shear_only, 10.0, 10.0, 1.0);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapShearOnlyYieldPointMidIncrementationRateICCustomRange)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1_IC_custom_range", true,
        YieldSurfacePoint::shear_only, 0.01, 3.0, 1.0e0);
  }

  TEST_F(
      ViscoplasticMaterialErrorMaps, TestGenerateErrorMapShearOnlyYieldPointLowIncrementationRateR)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1em3_R", false,
        YieldSurfacePoint::shear_only, 0.01, 0.01, 1.0e-3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapShearOnlyYieldPointLowIncrementationRateICSameRangeAsR)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1em3_IC_same_range_as_R", true,
        YieldSurfacePoint::shear_only, 0.01, 0.01, 1.0e-3);
  }

  TEST_F(
      ViscoplasticMaterialErrorMaps, TestGenerateErrorMapShearOnlyYieldPointLowIncrementationRateIC)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1em3_IC", true,
        YieldSurfacePoint::shear_only, 0.1, 0.1, 1.0e-3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapShearOnlyYieldPointLowIncrementationRateICCustomRange)
  {
    generate_error_map("shear_only_yield_point_incrementation_rate_1em3_IC_custom_range", true,
        YieldSurfacePoint::shear_only, 0.005, 0.2, 1.0e-3);
  }



  // Error maps for tension-shear yield surface point
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointHighIncrementationRateR)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1e3_R", false,
        YieldSurfacePoint::tension_shear, 0.01, 0.01, 1.0e3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointHighIncrementationRateICSameRangeAsR)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1e3_IC_same_range_as_R", true,
        YieldSurfacePoint::tension_shear, 0.01, 0.01, 1.0e3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointHighIncrementationRateIC)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1e3_IC", true,
        YieldSurfacePoint::tension_shear, 20.0, 20.0, 1.0e3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointHighIncrementationRateICCustomRange)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1e3_IC_custom_range", true,
        YieldSurfacePoint::tension_shear, 0.1, 10.0, 1.0e3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointMidIncrementationRateR)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1_R", false,
        YieldSurfacePoint::tension_shear, 0.01, 0.01, 1.0);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointMidIncrementationRateICSameRangeAsR)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1_IC_same_range_as_R", true,
        YieldSurfacePoint::tension_shear, 0.01, 0.01, 1.0);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointMidIncrementationRateIC)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1_IC", true,
        YieldSurfacePoint::tension_shear, 10.0, 10.0, 1.0);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointMidIncrementationRateICCustomRange)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1_IC_custom_range", true,
        YieldSurfacePoint::tension_shear, 0.008, 10.0, 1.0e0);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointLowIncrementationRateR)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1em3_R", false,
        YieldSurfacePoint::tension_shear, 0.01, 0.01, 1.0e-3);
  }
  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointLowIncrementationRateICSameRangeAsR)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1em3_IC_same_range_as_R",
        true, YieldSurfacePoint::tension_shear, 0.01, 0.01, 1.0e-3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointLowIncrementationRateIC)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1em3_IC", true,
        YieldSurfacePoint::tension_shear, 0.1, 0.1, 1.0e-3);
  }

  TEST_F(ViscoplasticMaterialErrorMaps,
      TestGenerateErrorMapTensionShearYieldPointLowIncrementationRateICCustomRange)
  {
    generate_error_map("tension_shear_yield_point_incrementation_rate_1em3_IC_custom_range", true,
        YieldSurfacePoint::tension_shear, 0.005, 0.02, 1.0e-3);
  }


}  // namespace
